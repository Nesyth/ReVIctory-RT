use std::ffi::c_void;

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READWRITE,
    VirtualQuery,
};

use super::super::{
    PAGES_64K, XMemAllocatePhysicalPages, XMemFreePhysicalPages, XMemMapPhysicalPages,
    XMemMapPhysicalPagesScatter, XMemVirtualAlloc, physical, shown_at, title_virtual_free,
    write_physical,
};
use super::*;

/// Whether the table shows `at`, and whether a fault mapped it.
fn mapped_at(at: usize) -> Option<bool> {
    table().get(&(at - at % PAGE)).map(|e| e.mapped)
}

/// One at a time: they count on the table and the views of before.
fn alone() -> std::sync::MutexGuard<'static, ()> {
    static ALONE: Mutex<()> = Mutex::new(());
    ALONE.lock().unwrap_or_else(|e| e.into_inner())
}

/// What a test asked to fail does so no longer once the test is over, a
/// failed one too.
struct Works;

impl Drop for Works {
    fn drop(&mut self) {
        PANIC_AT.store(0, Ordering::SeqCst);
        REFUSED.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

fn allocate(n: usize) -> Vec<usize> {
    let (mut pages, mut given) = (vec![0; n], n);
    assert_eq!(
        XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
        1
    );
    pages
}

fn reserve(n: usize) -> usize {
    let at = XMemVirtualAlloc(
        std::ptr::null_mut(),
        n * PAGE,
        MEM_RESERVE | PAGES_64K,
        0,
        PAGE_READWRITE,
    );
    assert!(!at.is_null());
    at as usize
}

fn state(at: usize) -> u32 {
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    assert_ne!(
        unsafe { VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) },
        0
    );
    info.State
}

/// The first word of the page at `at`, read through the table as our GPU
/// side reads it.
fn through_table(at: usize) -> Option<u64> {
    let mut word = [0u8; 8];
    read_write(at, word.as_mut_ptr(), 8, false).then(|| u64::from_le_bytes(word))
}

fn word(at: usize) -> *mut u64 {
    at as *mut u64
}

/// Copies go into the table and map nothing; what they show is read
/// through it, and a processor's read faults the page in, showing the
/// same; a later copy over a page so mapped unmaps it, and the next read
/// faults in the new page; a copy from a page the table shows takes its
/// page; DirectStorage's writes are seen there; unmapped pages read as
/// nothing.
#[test]
fn copies_go_into_the_table_and_pages_are_mapped_when_touched() {
    let _alone = alone();
    const N: usize = 4;
    let pages = allocate(N);
    let (pool, heap) = (reserve(N), reserve(3 * N));
    let at = |base: usize, k: usize| base + k * PAGE;
    // The pool shows the pages, each marked.
    let to: Vec<*mut c_void> = (0..N).map(|k| at(pool, k) as *mut c_void).collect();
    assert_eq!(
        XMemMapPhysicalPagesScatter(to.as_ptr(), N, pages.as_ptr()),
        1
    );
    for k in 0..N {
        // SAFETY: mapped read-write.
        unsafe { word(at(pool, k)).write(100 + k as u64) };
    }
    assert_eq!(
        copies(&[(heap as u64, pool as u64, (N * PAGE) as u64)]),
        Some(true)
    );
    for k in 0..N {
        assert_eq!(state(at(heap, k)), MEM_RESERVE, "not mapped");
        assert_eq!(mapped_at(at(heap, k)), Some(false));
        assert_eq!(through_table(at(heap, k)), Some(100 + k as u64));
    }
    assert!(
        physical()
            .views
            .range(heap..heap + 3 * N * PAGE)
            .next()
            .is_none()
    );
    // A read in place faults the page in.
    // SAFETY: the table shows the page; the fault maps it.
    assert_eq!(unsafe { word(at(heap, 1)).read_volatile() }, 101);
    assert_eq!(mapped_at(at(heap, 1)), Some(true));
    assert_eq!(state(at(heap, 1)), MEM_COMMIT);
    assert_eq!(state(at(heap, 2)), MEM_RESERVE, "only the page touched");
    // A write through it lands in the physical page, seen at the pool.
    // SAFETY: mapped now.
    unsafe { word(at(heap, 1)).write_volatile(7) };
    // SAFETY: mapped read-write.
    assert_eq!(unsafe { word(at(pool, 1)).read() }, 7);
    // Another page copied over the page mapped: it goes; the next read
    // faults in the new one.
    assert_eq!(
        copies(&[(at(heap, 1) as u64, at(pool, 3) as u64, PAGE as u64)]),
        Some(true)
    );
    assert_eq!(mapped_at(at(heap, 1)), Some(false));
    assert_eq!(state(at(heap, 1)), MEM_RESERVE);
    // SAFETY: as above.
    assert_eq!(unsafe { word(at(heap, 1)).read_volatile() }, 103);
    // From a page the table shows (heap 0 shows pool 0) to another
    // address, and from what the same call just copied.
    assert_eq!(
        copies(&[
            (at(heap, N) as u64, heap as u64, PAGE as u64),
            (at(heap, N + 1) as u64, at(heap, N) as u64, PAGE as u64)
        ]),
        Some(true)
    );
    assert_eq!(through_table(at(heap, N)), Some(100));
    assert_eq!(through_table(at(heap, N + 1)), Some(100));
    // DirectStorage writes into the physical page: seen through the
    // table at each address showing it, which are said to it.
    assert!(write_physical(&pages[..1], 0, &55u64.to_le_bytes()));
    for k in [0, N, N + 1] {
        assert_eq!(through_table(at(heap, k)), Some(55));
    }
    let mut shown: Vec<usize> = shown_at(&pages[..1], 0, 8)
        .into_iter()
        .map(|r| r.0)
        .collect();
    shown.sort_unstable();
    let mut want = vec![pool, heap, at(heap, N), at(heap, N + 1)];
    want.sort_unstable();
    assert_eq!(shown, want);
    // Unmapped (null pages): nothing there any more.
    assert_eq!(
        copies(&[(heap as u64, 0, (3 * N * PAGE) as u64)]),
        Some(true)
    );
    assert!(
        (0..3 * N)
            .all(|k| mapped_at(at(heap, k)).is_none() && state(at(heap, k)) == MEM_RESERVE)
    );
    assert_eq!(through_table(heap), None);
    assert_eq!(shown_at(&pages[..1], 0, 8), vec![(pool, 8)]);
    // Not on whole pages: done as before.
    assert_eq!(copies(&[(heap as u64 + 8, pool as u64, PAGE as u64)]), None);
    assert_eq!(
        XMemMapPhysicalPagesScatter(to.as_ptr(), N, std::ptr::null()),
        1
    );
    assert_eq!(XMemFreePhysicalPages(N, pages.as_ptr()), 1);
}

/// One physical page at two addresses through the table: a write at one,
/// faulted in, reads at the other; the title's own map of an address
/// takes it out of the table; a freed reservation leaves it.
#[test]
fn one_page_at_two_addresses_and_the_title_taking_one_back() {
    // The title's maps and frees look at the table only with it on: off,
    // they take the path of 11:55 (`super::legacy`). `VICTORY_SOFT_PAGES=1`
    // runs this.
    if level() == 0 {
        eprintln!("skipped: the table of streamed pages is off (VICTORY_SOFT_PAGES=1 runs it)");
        return;
    }
    let _alone = alone();
    let pages = allocate(2);
    let (pool, heap) = (reserve(2), reserve(4));
    assert_eq!(
        XMemMapPhysicalPages(pool as *mut c_void, 2, pages.as_ptr()),
        pool as *mut c_void
    );
    assert_eq!(
        copies(&[
            (heap as u64, pool as u64, PAGE as u64),
            ((heap + 2 * PAGE) as u64, pool as u64, PAGE as u64)
        ]),
        Some(true)
    );
    // SAFETY: the table shows both; each fault maps one.
    unsafe {
        word(heap).write_volatile(0xabc);
        assert_eq!(word(heap + 2 * PAGE).read_volatile(), 0xabc);
    }
    // The title maps the second page itself where the table showed one.
    let second = (heap + 2 * PAGE) as *mut c_void;
    assert_eq!(XMemMapPhysicalPages(second, 1, pages[1..].as_ptr()), second);
    assert_eq!(mapped_at(heap + 2 * PAGE), None, "the title's own now");
    assert!(physical().views.contains_key(&(heap + 2 * PAGE)));
    // SAFETY: mapped by the title.
    assert_eq!(unsafe { word(heap + 2 * PAGE).read() }, 0);
    assert_eq!(XMemMapPhysicalPages(second, 1, std::ptr::null()), second);
    // The title frees its reservation: the table forgets what it showed
    // there, mapped by a fault or not.
    assert_eq!(
        copies(&[((heap + PAGE) as u64, pool as u64, PAGE as u64)]),
        Some(true)
    );
    assert_eq!(mapped_at(heap), Some(true));
    title_virtual_free(heap as *mut c_void, 0, MEM_RELEASE);
    assert!(table().range(heap..heap + 4 * PAGE).next().is_none());
    assert_eq!(
        XMemMapPhysicalPages(pool as *mut c_void, 2, std::ptr::null()),
        pool as *mut c_void
    );
    assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
}

/// With the table off the title's maps take the path of 11:55
/// (`super::legacy`), and nothing is noted of its reservations.
fn off() -> bool {
    if level() == 0 {
        eprintln!("skipped: the table of streamed pages is off (VICTORY_SOFT_PAGES=1 runs it)");
    }
    level() == 0
}

/// The title's scattered maps, done beside it as `level` says, for as long
/// as this lives (on this thread).
struct Aside;
impl Aside {
    fn of(level: u8) -> Aside {
        ASIDE_IN_TEST.set(Some(level));
        Aside
    }
}
impl Drop for Aside {
    fn drop(&mut self) {
        ASIDE_IN_TEST.set(None);
    }
}

fn scatter(at: usize, pages: &[usize]) {
    let to: Vec<*mut c_void> = (0..pages.len()).map(|k| (at + k * PAGE) as *mut c_void).collect();
    assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), to.len(), pages.as_ptr()), 1);
}

fn within(what: impl Fn() -> bool) -> bool {
    let began = std::time::Instant::now();
    while began.elapsed().as_secs() < 10 {
        if what() {
            return true;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    false
}

/// Whether `thread` is still at it a moment later.
fn waits<T>(thread: &std::thread::JoinHandle<T>) -> bool {
    std::thread::sleep(std::time::Duration::from_millis(150));
    !thread.is_finished()
}

/// Scattered maps make no system call: what is mapped is read through the
/// table and mapped when touched; what is unmapped is told of nowhere at
/// once and unmapped beside the title; a copy takes a page from there.
#[test]
fn scattered_maps_are_made_when_touched() {
    if off() {
        return;
    }
    let _alone = alone();
    let _aside = Aside::of(2);
    let pages = allocate(3);
    let (cpu, heap) = (reserve(3), reserve(1));
    for (k, page) in pages.iter().enumerate() {
        assert!(write_physical(&[*page], 0, &(40 + k as u64).to_le_bytes()));
    }
    scatter(cpu, &pages);
    for k in 0..3 {
        assert_eq!(state(cpu + k * PAGE), MEM_RESERVE);
        assert_eq!(through_table(cpu + k * PAGE), Some(40 + k as u64));
    }
    assert!(physical().views.range(cpu..cpu + 3 * PAGE).next().is_none());
    // SAFETY: the table shows it; the fault maps it.
    assert_eq!(unsafe { word(cpu + PAGE).read_volatile() }, 41);
    assert_eq!(mapped_at(cpu + PAGE), Some(true));
    assert_eq!(state(cpu), MEM_RESERVE, "only the page touched");
    assert!(map_now(cpu + PAGE), "mapped already");
    // Writes into the pages are told at these addresses.
    assert_eq!(shown_at(&pages[1..2], 0, 8), [(cpu + PAGE, 8)]);
    assert_eq!(shown_at(&pages[..1], 0, 8), [(cpu, 8)]);
    assert_eq!(copies(&[(heap as u64, cpu as u64, PAGE as u64)]), Some(true));
    assert_eq!(through_table(heap), Some(40));
    // The kernel writes: mapped first.
    before_kernel_write(cpu + 2 * PAGE + 8, 8);
    assert_eq!(state(cpu + 2 * PAGE), MEM_COMMIT);
    // Unmapped, the thread beside held: gone from every note in the call.
    let _held = PAUSE_LEAVING.hold(cpu, 3);
    scatter(cpu, &[0, 0, 0]);
    assert!((0..3).all(|k| mapped_at(cpu + k * PAGE).is_none()));
    assert!(shown_at(&pages[1..2], 0, 8).is_empty() && shown_at(&pages[2..], 0, 8).is_empty());
    assert!(PAUSE_LEAVING.reached());
    PAUSE_LEAVING.let_on();
    assert!(within(|| (0..3).all(|k| state(cpu + k * PAGE) == MEM_RESERVE)));
    assert!(within(|| !leaving().views.keys().any(|at| (cpu..cpu + 3 * PAGE).contains(at))));
    // And again, over placeholders of one page each.
    scatter(cpu, &[pages[2], 0, pages[1]]);
    // SAFETY: as above.
    assert_eq!(unsafe { (word(cpu).read_volatile(), word(cpu + 2 * PAGE).read_volatile()) }, (42, 41));
    scatter(cpu, &[0, 0, 0]);
    assert_eq!(copies(&[(heap as u64, 0, PAGE as u64)]), Some(true));
    assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
}

/// Done beside the title: mapped with nobody touching them.
#[test]
fn scattered_maps_are_made_beside_the_title() {
    if off() {
        return;
    }
    let _alone = alone();
    let _aside = Aside::of(1);
    let pages = allocate(4);
    let cpu = reserve(4);
    scatter(cpu, &pages);
    assert!(within(|| (0..4).all(|k| mapped_at(cpu + k * PAGE) == Some(true) && state(cpu + k * PAGE) == MEM_COMMIT)));
    // The same pages again: nothing changes.
    scatter(cpu, &pages);
    assert!((0..4).all(|k| mapped_at(cpu + k * PAGE) == Some(true)));
    scatter(cpu, &[0; 4]);
    assert!(within(|| (0..4).all(|k| state(cpu + k * PAGE) == MEM_RESERVE)));
    assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
}

/// A thread that touches pages one after the other finds the next ones
/// mapped beside it, once it has touched two, and none before.
#[test]
fn the_pages_after_those_touched_are_mapped_ahead() {
    if off() {
        return;
    }
    let _alone = alone();
    let _aside = Aside::of(2);
    let pages = allocate(8);
    let cpu = reserve(8);
    scatter(cpu, &pages);
    let mapped = || (0..8).filter(|&k| mapped_at(cpu + k * PAGE) == Some(true)).collect::<Vec<_>>();
    AHEAD_IN_TEST.set(Some(3));
    // SAFETY: the table shows it; the fault maps it.
    let touch = |k: usize| unsafe { word(cpu + k * PAGE).read_volatile() };
    touch(6);
    touch(2);
    std::thread::sleep(std::time::Duration::from_millis(60));
    assert_eq!(mapped(), [2, 6]);
    touch(3);
    assert!(within(|| mapped() == [2, 3, 4, 5, 6]), "{:?}", mapped());
    AHEAD_IN_TEST.set(Some(0));
    touch(0);
    touch(1);
    std::thread::sleep(std::time::Duration::from_millis(60));
    assert_eq!(mapped(), [0, 1, 2, 3, 4, 5, 6]);
    AHEAD_IN_TEST.set(None);
    // SAFETY: a plain query.
    let me = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    let mine = BY_THREAD.lock().unwrap_or_else(|e| e.into_inner()).get(&me).copied().unwrap_or_default();
    assert_eq!((mine[0], mine[3]), (5, 2));
    scatter(cpu, &[0; 8]);
    settled();
    assert_eq!(XMemFreePhysicalPages(8, pages.as_ptr()), 1);
}

/// What is written into the pages behind an address is there for who reads
/// it, through the table and at the address, and nothing is mapped for it;
/// pages that are mapped, or are not the table's, are not taken.
#[test]
fn pages_behind_an_address_are_written_with_no_mapping() {
    if off() {
        return;
    }
    let _alone = alone();
    let _aside = Aside::of(2);
    let pages = allocate(4);
    let cpu = reserve(4);
    // In place, and (the pages out of order) through a buffer.
    for order in [[0, 1, 2, 3], [2, 0, 3, 1]] {
        scatter(cpu, &order.map(|i: usize| pages[i]));
        let (at, len) = (cpu + PAGE + 0x100, 2 * PAGE);
        let before = through_table(cpu + PAGE);
        let behind = behind_now(at, len).expect("the table's, not mapped");
        let mut round = 0u8;
        let wrote = behind.write(|out: &mut [u8]| {
            assert_eq!(out.len(), len);
            for (i, byte) in out.iter_mut().enumerate() {
                *byte = (i % 251) as u8;
            }
            round += 1;
            Ok::<usize, ()>(len)
        });
        assert_eq!((wrote, round), (Some(Ok(())), 1));
        assert_eq!(super::super::TOLD.take(), [(at, len)]);
        assert!((0..4).all(|k| state(cpu + k * PAGE) == MEM_RESERVE && mapped_at(cpu + k * PAGE) == Some(false)));
        assert_eq!(through_table(cpu + PAGE), before, "the bytes before it");
        assert_eq!(through_table(cpu + 2 * PAGE), Some(u64::from_le_bytes(std::array::from_fn(|i| ((0xff00 + i) % 251) as u8))));
        // SAFETY: the table shows it; the fault maps it.
        let seen = |i: usize| unsafe { ((at + i) as *const u8).read_volatile() };
        for i in [0, 1, PAGE - 0x101, PAGE - 0x100, PAGE, len - 1] {
            assert_eq!(seen(i), (i % 251) as u8, "{i}");
        }
        // Mapped by that: no longer taken.
        assert!(behind_now(at, len).is_none());
        // An error is the caller's, and is told.
        let failed = behind_now(cpu, 8).expect("not touched").write(|_| Err(5));
        assert_eq!(failed, Some(Err(5)));
        assert_eq!(super::super::TOLD.take(), [(cpu, 8)]);
        // The address shows other pages by the end of it: told, so that
        // it is written again there. Mapped meanwhile: it is the same.
        let held = behind_now(cpu, 8).expect("not touched");
        assert!(held.still());
        // SAFETY: the table shows it.
        unsafe { word(cpu).read_volatile() };
        assert!(held.still(), "mapped, the same page");
        scatter(cpu, &[pages[order[1]]]);
        assert!(!held.still(), "another page");
        scatter(cpu, &[0]);
        assert!(!held.still(), "nothing");
        scatter(cpu, &[pages[order[0]]]);
        assert!(held.still());
        scatter(cpu, &[0; 4]);
        settled();
        assert!(behind_now(cpu, 8).is_none(), "nothing there");
    }
    // Off unless asked for (the run's `VICTORY_SOFT_WRITE_PAGES`).
    scatter(cpu, &pages);
    assert_eq!(behind(cpu, 8).is_some(), writes_pages());
    scatter(cpu, &[0; 4]);
    assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
}

/// A map at an address whose old view is still to go waits for it, though
/// the thread that unmaps it is slow: the title never sees the old page
/// there. So does a map of another page over one that is mapped.
#[test]
fn a_scattered_map_waits_for_the_view_it_replaces() {
    if off() {
        return;
    }
    let _alone = alone();
    let _aside = Aside::of(2);
    let pages = allocate(2);
    let cpu = reserve(1);
    for (k, page) in pages.iter().enumerate() {
        assert!(write_physical(&[*page], 0, &(70 + k as u64).to_le_bytes()));
    }
    scatter(cpu, &pages[..1]);
    // SAFETY: the table shows it.
    assert_eq!(unsafe { word(cpu).read_volatile() }, 70);
    let _held = PAUSE_LEAVING.hold(cpu, 1);
    scatter(cpu, &[0]);
    assert!(PAUSE_LEAVING.reached());
    let second = pages[1];
    let title = std::thread::spawn(move || {
        let _aside = Aside::of(2);
        scatter(cpu, &[second]);
        // SAFETY: as above.
        unsafe { word(cpu).read_volatile() }
    });
    let waited = waits(&title);
    PAUSE_LEAVING.let_on();
    assert_eq!(title.join().unwrap(), 71);
    assert!(waited, "it went on with the old view there");
    // Over a page mapped: in the call.
    scatter(cpu, &pages[..1]);
    // SAFETY: as above.
    assert_eq!(unsafe { word(cpu).read_volatile() }, 70);
    scatter(cpu, &[0]);
    assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
}

/// A reader in place that began after the title's unmapping returned, and
/// before its view is unmapped beside it, does not find the page there,
/// though the system says it is; one that found it before is waited for by
/// the title's call (`victory_gpu::title_memory_reading`'s promise). The
/// readers hold nothing up beside the title.
#[test]
fn a_reader_in_place_does_not_find_the_view_that_leaves() {
    if off() {
        return;
    }
    let _alone = alone();
    let _aside = Aside::of(2);
    let pages = allocate(1);
    let cpu = reserve(1);
    let touched = || {
        scatter(cpu, &pages);
        // SAFETY: the table shows it.
        unsafe { word(cpu).write_volatile(61) };
    };
    touched();
    let there = || victory_gpu::title_memory_there(cpu, PAGE);
    // After the call: not there, and unmapped with the reader reading.
    let held = PAUSE_BESIDE.hold(cpu, 1);
    scatter(cpu, &[0]);
    assert!(PAUSE_BESIDE.reached());
    let reading = victory_gpu::title_memory_reading();
    assert_eq!(state(cpu), MEM_COMMIT, "still there as the system has it");
    assert!(!there(), "read in place, and it goes");
    drop(held);
    assert!(within(|| state(cpu) == MEM_RESERVE), "a reader in its way");
    drop(reading);
    assert!(within(|| !leaving().views.contains_key(&cpu)));
    // Before the call: it waits for the reader, who keeps the page.
    touched();
    let reading = victory_gpu::title_memory_reading();
    assert!(there());
    let title = std::thread::spawn(move || {
        let _aside = Aside::of(2);
        scatter(cpu, &[0]);
    });
    assert!(waits(&title));
    // SAFETY: there, and nothing unmaps it while the reader reads.
    assert_eq!((state(cpu), unsafe { word(cpu).read_volatile() }), (MEM_COMMIT, 61));
    drop(reading);
    title.join().unwrap();
    assert!(within(|| state(cpu) == MEM_RESERVE));
    // Mapped again it is there again.
    touched();
    assert!(there());
    scatter(cpu, &[0]);
    settled();
    assert_eq!(XMemFreePhysicalPages(1, pages.as_ptr()), 1);
}

/// Readers in place that ask what is there and read it, beside a title
/// that maps and unmaps: none meets an unmapping. (The control, what
/// leaves not told ([`leaves`]): some 800 of 360,000 did.)
#[test]
fn readers_in_place_meet_no_unmapping() {
    if off() {
        return;
    }
    let _alone = alone();
    const N: usize = 8;
    let pages = allocate(N);
    let cpu = reserve(N);
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let readers: Vec<_> = (0..3)
        .map(|_| {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let (mut read, mut lost) = (0u64, 0u64);
                while !stop.load(Ordering::Relaxed) {
                    for k in 0..N {
                        let reading = victory_gpu::title_memory_reading();
                        if !victory_gpu::title_memory_there(cpu + k * PAGE, PAGE) {
                            continue;
                        }
                        for _ in 0..40 {
                            std::hint::spin_loop();
                        }
                        // (Asked of the system in place of a read: a lost
                        // page would end the test program.)
                        if state(cpu + k * PAGE) == MEM_COMMIT { read += 1 } else { lost += 1 }
                        drop(reading);
                    }
                }
                (read, lost)
            })
        })
        .collect();
    let _aside = Aside::of(1);
    let began = std::time::Instant::now();
    while began.elapsed().as_millis() < 800 {
        scatter(cpu, &pages);
        for k in 0..N {
            // SAFETY: the table shows it, or it is mapped.
            unsafe { word(cpu + k * PAGE).read_volatile() };
        }
        scatter(cpu, &[0; N]);
    }
    stop.store(true, Ordering::Relaxed);
    let (read, lost) = readers.into_iter().map(|r| r.join().unwrap()).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    println!("read {read}, lost {lost}");
    assert!(read > 0);
    assert_eq!(lost, 0, "of {read}");
    assert!(within(|| (0..N).all(|k| state(cpu + k * PAGE) == MEM_RESERVE)));
    assert_eq!(XMemFreePhysicalPages(N, pages.as_ptr()), 1);
}

/// What the title writes to a file from pages nothing has touched is what
/// they hold, whichever call it uses, and what it reads from one is there:
/// the kernel does not fault them in. (What each did before: failed with
/// `ERROR_NOACCESS`, as the first assertion of the host's own says.)
#[test]
fn the_kernel_reads_and_writes_pages_nothing_touched() {
    use crate::modules::files;
    use std::os::windows::io::AsRawHandle;
    if off() {
        return;
    }
    let _alone = alone();
    let _aside = Aside::of(2);
    const N: usize = 8;
    let pages = allocate(N);
    let cpu = reserve(N);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a save");
    let mut x = 7u32;
    let data: Vec<u8> = (0..N * PAGE)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (x >> 24) as u8
        })
        .collect();
    for (k, page) in pages.iter().enumerate() {
        assert!(write_physical(&[*page], 0, &data[k * PAGE..(k + 1) * PAGE]));
    }
    let anew = || {
        scatter(cpu, &[0; N]);
        scatter(cpu, &pages);
        settled();
        assert!((0..N).all(|k| mapped_at(cpu + k * PAGE) == Some(false)));
    };
    let (at, len) = (cpu + 100, 5 * PAGE + 33);
    let want = &data[100..100 + len];
    let written = |f: &dyn Fn(*mut c_void) -> i32| {
        let file = std::fs::File::create(&path).unwrap();
        let done = f(file.as_raw_handle().cast());
        drop(file);
        (done, std::fs::read(&path).unwrap())
    };
    let mut n = 0u32;
    let n_at = &raw mut n as usize;
    // The host's own.
    anew();
    // SAFETY: a file of ours; the pages are the test's.
    let (done, _) = written(&|file| unsafe {
        windows_sys::Win32::Storage::FileSystem::WriteFile(file, at as *const u8, len as u32, n_at as *mut u32, std::ptr::null_mut())
    });
    assert_eq!(done, 0, "the kernel does not fault them in");
    // Ours; and as if the pages went after they were mapped.
    for unmapped in [false, true] {
        anew();
        files::tests::unmapped(unmapped);
        let (done, got) = written(&|file| files::WriteFile(file, at as *const u8, len as u32, n_at as *mut u32, std::ptr::null_mut()));
        files::tests::unmapped(false);
        assert!(done != 0 && got == want, "{unmapped}");
        assert_eq!(n as usize, len);
    }
    // The C library's, small and large pieces.
    for piece in [1usize, 100, len] {
        anew();
        let name: Vec<u16> = path.to_string_lossy().encode_utf16().chain([0]).collect();
        let mode: Vec<u16> = "wb".encode_utf16().chain([0]).collect();
        let file = files::_wfopen(name.as_ptr(), mode.as_ptr());
        assert!(!file.is_null());
        assert_eq!(files::fwrite(at as *const u8, piece, len / piece, file), len / piece);
        files::tests::close(file);
        assert!(std::fs::read(&path).unwrap() == want[..len / piece * piece], "{piece}");
    }
    // Read back into pages nothing touched.
    std::fs::write(&path, want).unwrap();
    for page in &pages {
        assert!(write_physical(&[*page], 0, &vec![0u8; PAGE]));
    }
    anew();
    let file = std::fs::File::open(&path).unwrap();
    assert_ne!(files::ReadFile(file.as_raw_handle().cast(), at as *mut u8, len as u32, &mut n, std::ptr::null_mut()), 0);
    // SAFETY: the test's pages.
    assert!(n as usize == len && unsafe { std::slice::from_raw_parts(at as *const u8, len) } == want);
    // A socket, sent from and received into such pages.
    use std::os::windows::io::AsRawSocket;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let one = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (two, _) = listener.accept().unwrap();
    for (k, page) in pages.iter().enumerate() {
        assert!(write_physical(&[*page], 0, &data[k * PAGE..(k + 1) * PAGE]));
    }
    anew();
    let small = 3000;
    let sent = crate::modules::net::send(one.as_raw_socket() as usize, (cpu + PAGE - 1000) as *const u8, small, 0);
    assert_eq!(sent, small);
    let mut got = 0;
    while got < small {
        let n = crate::modules::net::recv(two.as_raw_socket() as usize, (cpu + 4 * PAGE - 1000 + got as usize) as *mut u8, small - got, 0);
        assert!(n > 0);
        got += n;
    }
    // SAFETY: the test's pages.
    let there = unsafe { std::slice::from_raw_parts((cpu + 4 * PAGE - 1000) as *const u8, small as usize) };
    assert!(there == &data[PAGE - 1000..PAGE + 2000]);
    scatter(cpu, &[0; N]);
    settled();
    assert_eq!(XMemFreePhysicalPages(N, pages.as_ptr()), 1);
}

/// A thread that panics while it maps or unmaps a page leaves no mark:
/// nobody waits for it for good, the threads beside the title go on.
#[test]
fn a_panic_leaves_nobody_waiting() {
    if off() {
        return;
    }
    let _alone = alone();
    let _aside = Aside::of(1);
    let _works = Works;
    let pages = allocate(2);
    let cpu = reserve(2);
    for (k, page) in pages.iter().enumerate() {
        assert!(write_physical(&[*page], 0, &(20 + k as u64).to_le_bytes()));
    }
    // Mapping: the thread beside the title panics at it. The title's next
    // call there does not wait for that, and the page is mapped when touched.
    PANIC_AT.store(cpu, Ordering::SeqCst);
    scatter(cpu, &pages[..1]);
    assert!(within(|| PANIC_AT.load(Ordering::SeqCst) == 0));
    assert!(within(|| MAPPING_NOW.load(Ordering::SeqCst) == 0));
    assert_eq!(mapped_at(cpu), Some(false));
    let first = pages[0];
    let title = std::thread::spawn(move || {
        let _aside = Aside::of(1);
        scatter(cpu, &[first]);
        // SAFETY: the table shows it.
        unsafe { word(cpu).read_volatile() }
    });
    assert!(within(|| title.is_finished()), "waits for a thread that is gone");
    assert_eq!(title.join().unwrap(), 20);
    // Unmapping: the same; the title's next call there does it itself.
    PANIC_AT.store(cpu, Ordering::SeqCst);
    scatter(cpu, &[0]);
    assert!(within(|| PANIC_AT.load(Ordering::SeqCst) == 0));
    assert!(within(|| !leaving().views.get(&cpu).is_some_and(|left| left.begun)));
    let second = pages[1];
    let title = std::thread::spawn(move || {
        let _aside = Aside::of(1);
        scatter(cpu, &[second]);
        // SAFETY: as above.
        unsafe { word(cpu).read_volatile() }
    });
    assert!(within(|| title.is_finished()), "waits for a thread that is gone");
    assert_eq!(title.join().unwrap(), 21);
    // The threads beside the title are there still: both, a page each.
    let _held = PAUSE_LEAVING.hold(cpu, 2);
    scatter(cpu + PAGE, &pages[..1]);
    assert!(within(|| mapped_at(cpu + PAGE) == Some(true)));
    scatter(cpu, &[0, 0]);
    assert!(within(|| [cpu, cpu + PAGE].iter().all(|at| leaving().views.get(at).is_some_and(|left| left.begun))));
    PAUSE_LEAVING.let_on();
    settled();
    // In a fault: tried again, and the access is made.
    let _aside = Aside::of(2);
    scatter(cpu, &pages[..1]);
    PANIC_AT.store(cpu, Ordering::SeqCst);
    // SAFETY: the table shows it.
    assert_eq!(unsafe { word(cpu).read_volatile() }, 20);
    assert_eq!(PANIC_AT.load(Ordering::SeqCst), 0);
    scatter(cpu, &[0]);
    settled();
    assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
}

/// A view Windows will not unmap: nobody waits for it for good, nobody finds
/// the old page there, and it goes once Windows lets it.
#[test]
fn a_view_that_cannot_be_unmapped_is_untouchable_and_tried_again() {
    use windows_sys::Win32::System::Memory::PAGE_NOACCESS;
    if off() {
        return;
    }
    let _alone = alone();
    let _aside = Aside::of(2);
    let _works = Works;
    let pages = allocate(2);
    let (cpu, heap) = (reserve(1), reserve(1));
    for (k, page) in pages.iter().enumerate() {
        assert!(write_physical(&[*page], 0, &(90 + k as u64).to_le_bytes()));
    }
    let refuse = |at: usize, n: u32| REFUSED.lock().unwrap().insert(at, n);
    let protection = |at: usize| {
        // SAFETY: plain data the query fills in.
        unsafe {
            let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery(at as *const c_void, &mut info, size_of_val(&info));
            info.Protect
        }
    };
    // SAFETY (both): the table shows it, or it is mapped.
    let touch = |at: usize| unsafe { word(at).read_volatile() };
    scatter(cpu, &pages[..1]);
    assert_eq!(touch(cpu), 90);
    // Once, twice: done in the same go.
    refuse(cpu, 2);
    scatter(cpu, &[0]);
    assert!(within(|| state(cpu) == MEM_RESERVE && !leaving().views.contains_key(&cpu)));
    // For longer: the call goes on, the old page is not to be had.
    scatter(cpu, &pages[..1]);
    assert_eq!(touch(cpu), 90);
    refuse(cpu, u32::MAX);
    scatter(cpu, &[0]);
    assert!(within(|| protection(cpu) == PAGE_NOACCESS));
    assert!(!victory_gpu::title_memory_there(cpu, 8));
    let second = pages[1];
    let title = std::thread::spawn(move || {
        let _aside = Aside::of(2);
        scatter(cpu, &[second]);
    });
    assert!(within(|| title.is_finished()), "waits for what never goes");
    title.join().unwrap();
    assert_eq!(mapped_at(cpu), Some(false));
    assert!(!map_now(cpu), "over the old view");
    assert_eq!(protection(cpu), PAGE_NOACCESS);
    // It can be unmapped again: by who touches the page.
    refuse(cpu, 0);
    assert_eq!(touch(cpu), 91);
    assert!(!leaving().views.contains_key(&cpu));
    // A page of the table's own, taken back while Windows refuses.
    assert_eq!(copies(&[(heap as u64, cpu as u64, PAGE as u64)]), Some(true));
    assert_eq!(touch(heap), 91);
    refuse(heap, u32::MAX);
    assert_eq!(copies(&[(heap as u64, 0, PAGE as u64)]), Some(true));
    assert_eq!(protection(heap), PAGE_NOACCESS);
    refuse(heap, 0);
    assert_eq!(copies(&[(heap as u64, cpu as u64, PAGE as u64)]), Some(true));
    assert_eq!(touch(heap), 91);
    assert_eq!(copies(&[(heap as u64, 0, PAGE as u64)]), Some(true));
    scatter(cpu, &[0]);
    settled();
    assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
}

/// Pages mapped again while their old views are still to go: those are
/// waited for before the call takes a lock, so that others go on meanwhile.
#[test]
fn old_views_are_waited_for_with_no_lock_held() {
    if off() {
        return;
    }
    let _alone = alone();
    let _aside = Aside::of(2);
    let pages = allocate(4);
    let cpu = reserve(4);
    let free = allocate(1);
    let other = reserve(1);
    scatter(cpu, &pages);
    for k in 0..4 {
        // SAFETY: the table shows it.
        unsafe { word(cpu + k * PAGE).write_volatile(k as u64) };
    }
    let _held = PAUSE_LEAVING.hold(cpu, 4);
    scatter(cpu, &[0; 4]);
    assert!(PAUSE_LEAVING.reached());
    let again: Vec<usize> = pages.iter().rev().copied().collect();
    let title = std::thread::spawn(move || {
        let _aside = Aside::of(2);
        scatter(cpu, &again);
        // SAFETY: as above.
        (0..4).map(|k| unsafe { word(cpu + k * PAGE).read_volatile() }).collect::<Vec<_>>()
    });
    assert!(waits(&title));
    // Another of the title's calls, and a reader, go on.
    let beside = std::thread::spawn(move || {
        let _aside = Aside::of(2);
        scatter(other, &free);
        // SAFETY: as above.
        unsafe { word(other).write_volatile(5) };
        drop(victory_gpu::title_memory_reading());
        scatter(other, &[0]);
        free[0]
    });
    let went_on = within(|| beside.is_finished());
    PAUSE_LEAVING.let_on();
    assert_eq!(title.join().unwrap(), [3, 2, 1, 0]);
    let page = beside.join().unwrap();
    assert!(went_on, "held up by the waiting");
    scatter(cpu, &[0; 4]);
    settled();
    assert_eq!(XMemFreePhysicalPages(1, &page), 1);
    assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
}

/// Every other way of mapping there waits for the old view too, and a
/// freed reservation has none left.
#[test]
fn what_maps_or_frees_there_waits_for_the_view_that_goes() {
    if off() {
        return;
    }
    let _alone = alone();
    let _aside = Aside::of(2);
    let pages = allocate(2);
    let cpu = reserve(2);
    assert!(write_physical(&pages[1..], 0, &81u64.to_le_bytes()));
    let touched = || {
        scatter(cpu, &pages[..1]);
        // SAFETY: the table shows it.
        unsafe { word(cpu).write_volatile(80) };
        let held = PAUSE_LEAVING.hold(cpu, 2);
        scatter(cpu, &[0]);
        assert!(PAUSE_LEAVING.reached());
        held
    };
    let held = touched();
    let second = pages[1];
    let title = std::thread::spawn(move || {
        let at = cpu as *mut c_void;
        assert_eq!(XMemMapPhysicalPages(at, 1, &second), at);
        // SAFETY: mapped by the title.
        unsafe { word(cpu).read_volatile() }
    });
    let waited = waits(&title);
    PAUSE_LEAVING.let_on();
    assert_eq!(title.join().unwrap(), 81);
    assert!(waited);
    assert_eq!(XMemMapPhysicalPages(cpu as *mut c_void, 1, std::ptr::null()), cpu as *mut c_void);
    drop(held);
    let _held = touched();
    let title = std::thread::spawn(move || title_virtual_free(cpu as *mut c_void, 0, MEM_RELEASE));
    let waited = waits(&title);
    PAUSE_LEAVING.let_on();
    title.join().unwrap();
    assert!(waited);
    assert!(!leaving().views.keys().any(|at| (cpu..cpu + 2 * PAGE).contains(at)));
    assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
}

/// A page being mapped by a fault is not changed meanwhile: a change told
/// before that mapping is would leave the GPU side taking the page for
/// mapped memory after it was unmapped.
#[test]
fn a_page_being_mapped_is_not_changed_until_it_is_told() {
    let _alone = alone();
    let pages = allocate(2);
    let (pool, heap) = (reserve(2), reserve(1));
    scatter(pool, &pages);
    for k in 0..2 {
        // SAFETY: mapped read-write.
        unsafe { word(pool + k * PAGE).write(90 + k as u64) };
    }
    assert_eq!(copies(&[(heap as u64, pool as u64, PAGE as u64)]), Some(true));
    let _held = PAUSE_MAPPING.hold(heap, 1);
    // SAFETY: the table shows it.
    let toucher = std::thread::spawn(move || unsafe { word(heap).read_volatile() });
    assert!(PAUSE_MAPPING.reached());
    let changer = std::thread::spawn(move || copies(&[(heap as u64, (pool + PAGE) as u64, PAGE as u64)]));
    let said = SLOW.load(Ordering::Relaxed);
    let waited = waits(&changer);
    assert!(within(|| SLOW.load(Ordering::Relaxed) > said), "a wait that long names itself");
    PAUSE_MAPPING.let_on();
    assert_eq!(changer.join().unwrap(), Some(true));
    assert!(matches!(toucher.join().unwrap(), 90 | 91));
    assert!(waited, "changed while it was being mapped");
    // (The toucher's read may have come after the change: mapped then.)
    // SAFETY: as above.
    assert_eq!(unsafe { word(heap).read_volatile() }, 91);
    assert_eq!(copies(&[(heap as u64, 0, PAGE as u64)]), Some(true));
    scatter(pool, &[0, 0]);
    assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
}

/// The title maps, writes, reads, and unmaps pages while threads beside it
/// map and unmap and others read the pages: what it reads where it mapped
/// a page is what it wrote into that page, always.
#[test]
fn what_the_title_reads_is_the_page_it_mapped() {
    if off() {
        return;
    }
    let _alone = alone();
    const N: usize = 24;
    let pages = allocate(N);
    let cpu = reserve(N);
    for level in [1, 2] {
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let readers: Vec<_> = (0..2)
            .map(|_| {
                let (stop, pages) = (stop.clone(), pages.clone());
                std::thread::spawn(move || {
                    let mut n = 0u64;
                    while !stop.load(Ordering::Relaxed) {
                        for k in 0..N {
                            n += u64::from(through_table(cpu + k * PAGE).is_some());
                            n += shown_at(&pages[k..k + 1], 0, 8).len() as u64;
                        }
                    }
                    n
                })
            })
            .collect();
        let _aside = Aside::of(level);
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as usize
        };
        // What each address shows (an index of `pages`), what each page holds.
        let (mut at, mut holds) = (vec![None; N], vec![0u64; N]);
        for page in &pages {
            assert!(write_physical(&[*page], 0, &0u64.to_le_bytes()));
        }
        let began = std::time::Instant::now();
        let mut rounds = 0;
        while began.elapsed().as_millis() < 700 {
            let (k, p) = (next() % N, next() % N);
            match next() % 4 {
                0 if at[k].is_some() => {
                    scatter(cpu + k * PAGE, &[0]);
                    at[k] = None;
                }
                // (A page at two addresses at once is allowed too.)
                _ => {
                    scatter(cpu + k * PAGE, &[pages[p]]);
                    at[k] = Some(p);
                }
            }
            let j = next() % N;
            if let Some(p) = at[j] {
                // SAFETY: the table shows it, or it is mapped.
                let seen = unsafe { word(cpu + j * PAGE).read_volatile() };
                assert_eq!(seen, holds[p], "round {rounds}, address {j}");
                holds[p] = next() as u64;
                // SAFETY: as above.
                unsafe { word(cpu + j * PAGE).write_volatile(holds[p]) };
            }
            rounds += 1;
        }
        stop.store(true, Ordering::Relaxed);
        assert!(readers.into_iter().map(|r| r.join().unwrap()).sum::<u64>() > 0 && rounds > 50, "{rounds}");
        scatter(cpu, &[0; N]);
        assert!(within(|| (0..N).all(|k| state(cpu + k * PAGE) == MEM_RESERVE)));
    }
    assert_eq!(XMemFreePhysicalPages(N, pages.as_ptr()), 1);
}

/// What the copies of title memory and the texture pass go by: a page of
/// the table read with an asking's number, and not changed since as they
/// are told, holds what was read. While the title maps and unmaps pages at
/// its processor's addresses, writes them there (the first touch maps them,
/// the later ones meet guards), has DirectStorage write into them, and views
/// them at the GPU's; with readers beside it all the while.
#[test]
fn what_is_not_told_changed_is_what_was_read() {
    if off() {
        return;
    }
    let _alone = alone();
    const N: usize = 6;
    let pages = allocate(N);
    let (cpu, gpu) = (reserve(N), reserve(N));
    for level in [1u8, 2] {
        let _aside = Aside::of(level);
        for page in &pages {
            assert!(write_physical(&[*page], 0, &0u64.to_le_bytes()));
        }
        // By the GPU's address: the newest read of each reader.
        let read: std::sync::Arc<[Mutex<[Option<(u64, u64)>; N]>; 2]> = std::sync::Arc::new([const { Mutex::new([None; N]) }; 2]);
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let readers: Vec<_> = (0..2)
            .map(|r| {
                let (read, stop) = (read.clone(), stop.clone());
                std::thread::spawn(move || {
                    while !stop.load(Ordering::Relaxed) {
                        for k in 0..N {
                            let asked = victory_gpu::title_memory_asking(gpu + k * PAGE, PAGE, r == 1 && k == 0);
                            let seen = through_table(gpu + k * PAGE);
                            read[r].lock().unwrap()[k] = seen.map(|v| (asked, v));
                        }
                    }
                })
            })
            .collect();
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as usize
        };
        // What each address shows (an index of `pages`), what each page holds.
        let (mut at_cpu, mut at_gpu, mut holds) = ([None; N], [None; N], [0u64; N]);
        let (mut rounds, mut known, mut changed) = (0u64, 0u64, 0u64);
        let mut ops: Vec<(usize, usize, usize, Option<usize>, Option<bool>)> = Vec::new();
        let began = std::time::Instant::now();
        while began.elapsed().as_millis() < 1200 {
            rounds += 1;
            let (k, p) = (next() % N, next() % N);
            let op = next() % 8;
            ops.push((op, k, p, at_cpu[k], mapped_at(cpu + k * PAGE)));
            match op {
                0 => {
                    scatter(cpu + k * PAGE, &[pages[p]]);
                    at_cpu[k] = Some(p);
                }
                1 => {
                    scatter(cpu + k * PAGE, &[0]);
                    at_cpu[k] = None;
                }
                2 | 3 => {
                    if let Some(p) = at_cpu[k] {
                        // SAFETY: the table shows it, or it is mapped.
                        let seen = unsafe { word(cpu + k * PAGE).read_volatile() };
                        assert_eq!(seen, holds[p], "round {rounds}");
                        holds[p] = next() as u64 | 1;
                        // SAFETY: as above.
                        unsafe { word(cpu + k * PAGE).write_volatile(holds[p]) };
                    }
                }
                4 | 5 => {
                    if let Some(p) = at_cpu[k]
                        && let Some(behind) = behind_now(cpu + k * PAGE, 8)
                    {
                        holds[p] = next() as u64 | 1;
                        let done = behind.write(|out: &mut [u8]| {
                            out.copy_from_slice(&holds[p].to_le_bytes());
                            std::thread::yield_now();
                            Ok::<usize, ()>(8)
                        });
                        assert_eq!(done, Some(Ok(())));
                    }
                }
                6 => {
                    let from = (0..N).find(|&j| at_cpu[j] == Some(p));
                    if let Some(j) = from {
                        let (to, from) = ((gpu + k * PAGE) as u64, (cpu + j * PAGE) as u64);
                        assert_eq!(copies(&[(to, from, PAGE as u64)]), Some(true));
                        at_gpu[k] = Some(p);
                    }
                }
                _ => {
                    assert!(write_physical(&pages[p..p + 1], 0, &(next() as u64 | 1).to_le_bytes()) || rounds == 0);
                    holds[p] = u64::from_le_bytes(super::super::page_window(&pages[p..p + 1], 0, 8).unwrap().bytes().try_into().unwrap());
                    super::super::pages_written(&pages[p..p + 1], 0, 8);
                }
            }
            for k in 0..N {
                let Some(p) = at_gpu[k] else { continue };
                for reader in read.iter() {
                    let Some((asked, value)) = reader.lock().unwrap()[k] else { continue };
                    if !victory_gpu::title_memory_unchanged(gpu + k * PAGE, PAGE, asked) {
                        changed += 1;
                        continue;
                    }
                    known += 1;
                    assert_eq!(value, holds[p], "level {level}, round {rounds}: read at {asked} and said to be what is there: {k} shows {p}; cpu {at_cpu:?} gpu {at_gpu:?}; {:?}", &ops[ops.len().saturating_sub(12)..]);
                }
            }
        }
        stop.store(true, Ordering::Relaxed);
        for reader in readers {
            reader.join().unwrap();
        }
        println!("level {level}: {rounds} rounds, {known} reads known to hold, {changed} not");
        assert!(known > 100 && changed > 100, "{known} {changed}");
        scatter(cpu, &[0; N]);
        assert_eq!(copies(&[(gpu as u64, 0, (N * PAGE) as u64)]), Some(true));
        settled();
    }
    assert_eq!(XMemFreePhysicalPages(N, pages.as_ptr()), 1);
}

#[test]
fn runs_are_pages_side_by_side() {
    assert_eq!(runs([1, 2, 3, 5, 7, 8].map(|k| k * PAGE).into_iter()), [(PAGE, 3), (5 * PAGE, 1), (7 * PAGE, 2)]);
    assert!(runs(std::iter::empty()).is_empty());
}

/// What a page costs in the table: copies of 2,048 pages over each other,
/// against the same done with views (`super::super::map_aliases`).
/// `cargo test --release -p victory-hle --lib soft_bench -- --ignored --nocapture`
#[test]
#[ignore = "a benchmark"]
fn soft_bench() {
    let _alone = alone();
    const N: usize = 2048;
    let pages = allocate(N);
    let (pool, heap) = (reserve(N), reserve(N));
    let to: Vec<*mut c_void> = (0..N).map(|k| (pool + k * PAGE) as *mut c_void).collect();
    assert_eq!(
        XMemMapPhysicalPagesScatter(to.as_ptr(), N, pages.as_ptr()),
        1
    );
    for soft in [true, false] {
        let started = std::time::Instant::now();
        for round in 0..10 {
            // Every page shows another one each round.
            let shift = (round * 7 % N) * PAGE;
            let ranges = [
                (
                    heap as u64,
                    (pool + shift) as u64,
                    (N * PAGE - shift) as u64,
                ),
                ((heap + N * PAGE - shift) as u64, pool as u64, shift as u64),
            ];
            let ranges: Vec<(u64, u64, u64)> = ranges.into_iter().filter(|r| r.2 > 0).collect();
            if soft {
                assert_eq!(copies(&ranges), Some(true));
            } else {
                assert!(super::super::map_aliases(&ranges));
            }
        }
        println!(
            "{}: {:.2} us a page",
            if soft { "table" } else { "views" },
            started.elapsed().as_secs_f64() * 1e6 / (10 * N) as f64
        );
        if soft {
            assert_eq!(copies(&[(heap as u64, 0, (N * PAGE) as u64)]), Some(true));
        } else {
            assert!(super::super::map_aliases(&[(
                heap as u64,
                0,
                (N * PAGE) as u64
            )]));
        }
    }
    assert_eq!(
        XMemMapPhysicalPagesScatter(to.as_ptr(), N, std::ptr::null()),
        1
    );
    assert_eq!(XMemFreePhysicalPages(N, pages.as_ptr()), 1);
}

/// What an unmapping (and a mapping) of one page takes by how many threads
/// do them at once, with and without another that asks the system about
/// pages meanwhile.
/// `VICTORY_SOFT_PAGES=1 cargo test --release -p victory-hle --lib leave_bench -- --ignored --nocapture`
#[test]
#[ignore = "a benchmark"]
fn leave_bench() {
    let _alone = alone();
    const N: usize = 8192;
    let pages = allocate(N);
    let cpu = reserve(N);
    let _aside = Aside::of(2);
    for load in [false, true] {
        for threads in [1usize, 2, 3, 4, 8] {
            let stop = AtomicBool::new(false);
            let mut us = [0.0; 2];
            std::thread::scope(|scope| {
                if load {
                    for _ in 0..4 {
                        scope.spawn(|| {
                            while !stop.load(Ordering::Relaxed) {
                                let at = Box::new([0u8; 1 << 20]);
                                std::hint::black_box(state(std::hint::black_box(&at[..]).as_ptr() as usize));
                                for k in (0..1 << 20).step_by(4096) {
                                    std::hint::black_box(at[k]);
                                }
                            }
                        });
                    }
                }
                for round in 0..4 {
                    scatter(cpu, &pages);
                    let next = AtomicUsize::new(0);
                    let each = |f: &(dyn Fn(usize) + Sync)| {
                        next.store(0, Ordering::SeqCst);
                        let began = std::time::Instant::now();
                        std::thread::scope(|s| {
                            for _ in 0..threads {
                                s.spawn(|| {
                                    loop {
                                        let k = next.fetch_add(1, Ordering::SeqCst);
                                        if k >= N {
                                            break;
                                        }
                                        f(cpu + k * PAGE);
                                    }
                                });
                            }
                        });
                        began.elapsed().as_secs_f64() * 1e6 / N as f64
                    };
                    let map = each(&|at| {
                        map_now(at);
                        // SAFETY: mapped.
                        unsafe { word(at).write_volatile(1) };
                    });
                    let gone = each(&|at| {
                        unmap_view(at);
                    });
                    // (Not the system's any more: as the fault's are.)
                    let mut table = table_mut();
                    for k in 0..N {
                        if let Some(e) = table.get_mut(&(cpu + k * PAGE)) {
                            e.mapped = false;
                            victory_gpu::title_memory_soft(cpu + k * PAGE, PAGE, true);
                        }
                    }
                    drop(table);
                    if round > 0 {
                        us[0] += map / 3.0;
                        us[1] += gone / 3.0;
                    }
                }
                stop.store(true, Ordering::Relaxed);
            });
            println!("{threads} threads, load {load}: a map {:.2} us, an unmapping {:.2} us (wall time over the pages)", us[0], us[1]);
        }
    }
    scatter(cpu, &vec![0; N]);
    settled();
    assert_eq!(XMemFreePhysicalPages(N, pages.as_ptr()), 1);
}

/// The title's own maps into its page pool (level 2): in the table, the
/// page mapped when the title's processor touches it, or before a kernel
/// write; a copy takes its page from there; an unmap of a page so mapped
/// unmaps it, and the physical page keeps what was written.
#[test]
fn the_titles_maps_into_its_pool_are_mapped_when_touched() {
    let _alone = alone();
    let pages = allocate(2);
    let (pool, heap) = (reserve(2), reserve(2));
    assert!(write_physical(&pages, 0, &[1u8; 8]));
    assert!(title_maps(&[(pool, pages[0]), (pool + PAGE, pages[1])]));
    assert_eq!(state(pool), MEM_RESERVE);
    assert_eq!(
        copies(&[(heap as u64, (pool + PAGE) as u64, PAGE as u64)]),
        Some(true)
    );
    assert_eq!(through_table(heap), Some(0));
    assert_eq!(through_table(pool), Some(u64::from_le_bytes([1; 8])));
    // SAFETY: the table shows it; the fault maps it.
    unsafe { word(pool).write_volatile(9) };
    assert_eq!(mapped_at(pool), Some(true));
    // A kernel write into a page the table shows: mapped first.
    before_kernel_write(pool + PAGE + 16, 8);
    assert_eq!(mapped_at(pool + PAGE), Some(true));
    assert_eq!(state(pool + PAGE), MEM_COMMIT);
    assert!(title_maps(&[(pool, 0), (pool + PAGE, 0)]));
    assert_eq!(state(pool), MEM_RESERVE);
    assert_eq!(mapped_at(pool), None);
    assert_eq!(copies(&[(heap as u64, 0, PAGE as u64)]), Some(true));
    // The physical page kept the write.
    assert!(title_maps(&[(pool, pages[0])]));
    assert_eq!(through_table(pool), Some(9));
    assert!(title_maps(&[(pool, 0)]));
    assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
}
