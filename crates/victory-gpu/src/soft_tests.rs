use super::*;

#[test]
fn bits_and_stamps_follow_the_table() {
    let _one = crate::watch::one_test_at_a_time();
    // Far from any real memory (and from the GPU-only test's, at 0x7e00...).
    let base = 0x7c00_0000_0000usize;
    assert!(!any(base, base + 4 * PAGE));
    title_memory_soft(base + PAGE, 2 * PAGE, true);
    assert!(any(base, base + 2 * PAGE));
    assert!(!all(base, base + 2 * PAGE));
    assert!(all(base + PAGE, base + 3 * PAGE));
    let (first, written) = writes(base + PAGE, base + 3 * PAGE).expect("all the table's");
    assert_eq!(written.len(), 2);
    assert!(written.iter().all(|&(_, w)| w < first));
    // Nothing new: nothing past the asking.
    let (second, again) = writes(base + PAGE, base + 3 * PAGE).unwrap();
    assert!(again.iter().all(|&(_, w)| w <= second));
    bytes_changed(base + 2 * PAGE, 1);
    let (_, after) = writes(base + PAGE, base + 3 * PAGE).unwrap();
    assert!(
        after
            .iter()
            .any(|&(page, w)| page == (base + 2 * PAGE) / PAGE && w > second)
    );
    title_memory_soft(base + PAGE, 2 * PAGE, false);
    assert!(!any(base, base + 4 * PAGE));
    assert!(writes(base + PAGE, base + 3 * PAGE).is_none());
}

/// Held by the tests that look at [`PENDING`] and call [`look_again`],
/// which takes every page out of the set and puts back those it cannot
/// guard yet: run beside each other, one test's page was out of the set,
/// or guarded and told by the other test's look, when it asserted.
static LOOKS_AGAIN: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A table of our own: the page's bytes by its address.
static FAKE: std::sync::Mutex<Option<std::collections::HashMap<usize, Vec<u8>>>> =
    std::sync::Mutex::new(None);

fn fake_read_write(title: usize, host: *mut u8, len: usize, write: bool) -> bool {
    let mut fake = FAKE.lock().unwrap();
    let Some(page) = fake
        .get_or_insert_with(Default::default)
        .get_mut(&(title - title % PAGE))
    else {
        return false;
    };
    let within = title % PAGE;
    // SAFETY: the caller's `len` bytes.
    let host = unsafe { std::slice::from_raw_parts_mut(host, len) };
    if write {
        page[within..within + len].copy_from_slice(host);
    } else {
        host.copy_from_slice(&page[within..within + len]);
    }
    true
}

fn fake_fault(_: usize, _: bool, _: usize) -> bool {
    false
}

/// A copy of title memory that holds a real hole (nothing mapped, and
/// not the table's) beside pages the table shows: the bulk read fails on
/// the hole and the copy goes on region by region (`host::read_sparse`).
/// The table's pages lie in reserved memory too, and must be read
/// through it, not taken for holes and filled with zeros (window copies
/// of the heap held zeros for streamed pages until the next change of
/// mapping: the ground and the body missing, play-20261127-232330).
#[test]
fn a_copy_around_a_hole_reads_the_table_pages_beside_it() {
    let _one = crate::watch::one_test_at_a_time();
    use windows_sys::Win32::System::Memory::{
        MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    use_soft_pages(SoftHooks {
        read_write: fake_read_write,
        fault: fake_fault,
    });
    // Four pages reserved: a hole, two the table shows, a hole.
    // SAFETY: a plain reservation of our own.
    let base = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE, PAGE_READWRITE) }
        as usize;
    assert_ne!(base, 0);
    for (k, byte) in [(1, 3u8), (2, 4u8)] {
        FAKE.lock()
            .unwrap()
            .get_or_insert_with(Default::default)
            .insert(base + k * PAGE, vec![byte; PAGE]);
        title_memory_soft(base + k * PAGE, PAGE, true);
    }
    let mut out = vec![0xffu8; 4 * PAGE];
    crate::host::copy_mapped(out.as_mut_ptr(), base as *const u8, 4 * PAGE, false);
    assert!(
        out[..PAGE].iter().all(|&b| b == 0),
        "the hole reads as zeros"
    );
    assert!(
        out[PAGE..2 * PAGE].iter().all(|&b| b == 3),
        "a table page beside a hole is read through the table"
    );
    assert!(out[2 * PAGE..3 * PAGE].iter().all(|&b| b == 4));
    assert!(out[3 * PAGE..].iter().all(|&b| b == 0));
    for k in [1, 2] {
        title_memory_soft(base + k * PAGE, PAGE, false);
    }
    // SAFETY: our reservation.
    unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
}

/// The kernel's copies of title memory (`crate::host`) read and write
/// pages the table shows through it, and the others as before, in one
/// call; the guards' questions about such pages are answered from the
/// table's stamps.
#[test]
fn copies_of_title_memory_go_through_the_table() {
    let _one = crate::watch::one_test_at_a_time();
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    use_soft_pages(SoftHooks {
        read_write: fake_read_write,
        fault: fake_fault,
    });
    // Three pages: the first committed, the next two only reserved (the
    // table shows the middle one).
    // SAFETY: plain reservations of our own.
    let base = unsafe { VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE, PAGE_READWRITE) }
        as usize;
    assert_ne!(base, 0);
    // SAFETY: `base` is the start of the 3-page reservation allocated above.
    let committed = unsafe { VirtualAlloc(base as *const _, PAGE, MEM_COMMIT, PAGE_READWRITE) };
    assert!(!committed.is_null());
    // SAFETY: committed just now.
    unsafe { (base as *mut u8).write_bytes(1, PAGE) };
    FAKE.lock()
        .unwrap()
        .get_or_insert_with(Default::default)
        .insert(base + PAGE, vec![2; PAGE]);
    title_memory_soft(base + PAGE, PAGE, true);
    let mut out = vec![0u8; 2 * PAGE];
    assert!(crate::host::read_into(
        (base + PAGE / 2) as *const u8,
        &mut out[..PAGE]
    ));
    assert!(
        out[..PAGE / 2].iter().all(|&b| b == 1) && out[PAGE / 2..PAGE].iter().all(|&b| b == 2)
    );
    // The third page is not there: not all read.
    assert!(!crate::host::read_into(
        (base + PAGE) as *const u8,
        &mut out
    ));
    // Written through the table, and the committed page in place.
    let bytes = vec![7u8; PAGE];
    crate::host::write_mapped((base + PAGE / 2) as *mut u8, bytes.as_ptr(), PAGE);
    // SAFETY: committed.
    assert_eq!(unsafe { ((base + PAGE - 1) as *const u8).read() }, 7);
    assert_eq!(
        FAKE.lock().unwrap().as_ref().unwrap()[&(base + PAGE)][PAGE / 2 - 1],
        7
    );
    assert_eq!(
        FAKE.lock().unwrap().as_ref().unwrap()[&(base + PAGE)][PAGE / 2],
        2
    );
    // The guards' question: the table's stamps.
    let (asked, _) =
        crate::watch::writes(base + PAGE, base + 2 * PAGE, true).expect("the table's");
    let (_, again) = crate::watch::writes(base + PAGE, base + 2 * PAGE, true).unwrap();
    assert!(again.iter().all(|&(_, w)| w <= asked), "nothing new");
    crate::watch::writing(base + PAGE + 8, 8);
    let (_, after) = crate::watch::writes(base + PAGE, base + 2 * PAGE, true).unwrap();
    assert!(after.iter().any(|&(_, w)| w > asked), "a notice stamps it");
    title_memory_soft(base + PAGE, PAGE, false);
    // SAFETY: our reservation.
    unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
}

/// The title's page pool is a view of the physical pages its page-mapping
/// copies put in its tiled heap, which the table shows there. What is
/// written through the pool (by the title's processor, which faults on a
/// guard of the pool's page set on the table page's behalf, or told: a
/// read into the pool) is a change of the table's page at the heap: the
/// GPU side's copies of the heap take it again, also where the table
/// shows only part of what they ask about, and the guards' quick answers
/// ("nothing new") leave such memory to them.
///
/// Before: nothing guarded the pool for a table page (the table page is
/// never guarded itself, and `cover` starts from guarded blocks), and a
/// notice of a write at the pool stamped only table pages at the pool:
/// the heap's copies kept what the page held when they first took it
/// (streamed vertex data, broken characters and black screens, run
/// play-20261127-214907).
#[test]
fn writes_through_the_pool_are_changes_of_the_table_pages_that_show_its_pages() {
    let _one = crate::watch::one_test_at_a_time();
    let _alone = LOOKS_AGAIN.lock().unwrap_or_else(|e| e.into_inner());
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEM_RELEASE, MEM_RESERVE,
        MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READWRITE, UnmapViewOfFile,
        VirtualAlloc, VirtualFree,
    };
    use_soft_pages(SoftHooks {
        read_write: fake_read_write,
        fault: fake_fault,
    });
    // Two physical pages; the pool: a view of both; the heap: two pages
    // reserved, the first of which the table shows (the pool's first
    // page), the second nothing.
    // SAFETY: a pagefile-backed section of our own.
    let section = unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            (2 * PAGE) as u32,
            std::ptr::null(),
        )
    };
    assert!(!section.is_null());
    // SAFETY: the whole of it.
    let pool = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * PAGE) }.Value as usize;
    assert_ne!(pool, 0);
    // SAFETY: a plain reservation of our own.
    let heap = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE) }
        as usize;
    assert_ne!(heap, 0);
    // As the runtime tells it (`xmem`'s `map` and `soft::apply`).
    crate::inplace::title_memory_view(pool, 2 * PAGE, section as usize, 0);
    FAKE.lock()
        .unwrap()
        .get_or_insert_with(Default::default)
        .insert(heap, vec![0; PAGE]);
    crate::watch::title_memory_unmapping(heap, PAGE);
    title_memory_soft(heap, PAGE, true);
    crate::watch::title_memory_remapped(heap, PAGE);
    crate::inplace::title_memory_view(heap, PAGE, section as usize, 0);
    let page = heap / PAGE;
    // (What the texture pass's warning says of the texture's pages.)
    let (shown, changed_at) = texture_pages(heap, 2 * PAGE);
    assert_eq!(shown, 1);
    assert!(changed_at.is_some_and(|at| at <= crate::frame::current()));
    let newer = |answer: &(u64, Vec<(usize, u64)>), than: u64| {
        answer.1.iter().any(|&(p, w)| p == page && w > than)
    };

    // A copy of the heap's table page takes it.
    let first = crate::watch::writes(heap, heap + PAGE, true).expect("the table's");
    let again = crate::watch::writes(heap, heap + PAGE, true).unwrap();
    assert!(!newer(&again, first.0), "nothing new");
    // The title's processor writes the pool's page: a fault, the pool's
    // guard opened, the heap's page stamped.
    // SAFETY: the pool is mapped read-write (read-only for the moment by
    // a guard of ours, which the fault opens).
    unsafe { (pool as *mut u64).write_volatile(0x5eed) };
    let after = crate::watch::writes(heap, heap + PAGE, true).unwrap();
    assert!(
        newer(&after, again.0),
        "a write through the pool is a change of the heap's page"
    );
    // A read into the pool, told: the same.
    crate::watch::writing(pool + 64, 8);
    let told = crate::watch::writes(heap, heap + PAGE, true).unwrap();
    assert!(
        newer(&told, after.0),
        "a told write at the pool stamps the heap's page"
    );

    // A copy that holds the table page and a page the table does not
    // show: the guards answer for the other, the table's stamps for it.
    let mixed = crate::watch::writes(heap, heap + 2 * PAGE, true).expect("view memory");
    let quiet = crate::watch::writes(heap, heap + 2 * PAGE, true).unwrap();
    assert!(!newer(&quiet, mixed.0), "nothing new");
    // SAFETY: as above.
    unsafe { (pool as *mut u64).add(1).write_volatile(0xfeed) };
    let changed = crate::watch::writes(heap, heap + 2 * PAGE, true).unwrap();
    assert!(
        newer(&changed, quiet.0),
        "the table's page in a copy of more is taken again"
    );
    // A page taken before and changed since is taken whole.
    assert_eq!(
        crate::watch::parts_written(&[(page, quiet.0)]),
        vec![u16::MAX]
    );
    // The quick answers do not speak for it.
    assert_eq!(
        crate::watch::nothing_new_quick(heap, heap + 2 * PAGE, u64::MAX),
        Some(false)
    );
    assert!(!crate::watch::nothing_new(
        heap,
        heap + 2 * PAGE,
        page,
        &[u64::MAX, u64::MAX],
        u64::MAX
    ));
    assert!(crate::watch::asked(heap, heap + PAGE).is_none());

    // The pool's page open across an asking (here the kernel writes it,
    // and the guards leave it alone; a page that rests after a fault is
    // the same), written meanwhile with nothing faulting, and guarded
    // again at the next asking: the table's page is taken again then.
    // (Before, only the first write's fault stamped it: run
    // play-20261127-225017, VICTORY_REFRESH_CHECK=1, windows of the heap
    // stale three refreshes in a row.)
    let kernel = crate::watch::kernel_writing(pool, 8);
    let open = crate::watch::writes(heap, heap + PAGE, true).unwrap();
    // SAFETY: mapped read-write, and open while the kernel writes it.
    unsafe { (pool as *mut u64).add(2).write_volatile(0xbeef) };
    drop(kernel);
    let guarded = crate::watch::writes(heap, heap + PAGE, true).unwrap();
    assert!(
        newer(&guarded, open.0),
        "what came through a view while it was open is taken when it is guarded again"
    );
    let calm = crate::watch::writes(heap, heap + PAGE, true).unwrap();
    assert!(!newer(&calm, guarded.0), "and nothing new after that");

    // Which of those also tell the textures there (`tell_textures`): a
    // view open until now, guarded again, yes; one that only cannot be
    // guarded for the moment, not at every asking.
    assert!(
        crate::watch::guard_soft_aliases(heap, heap + PAGE).is_empty(),
        "guarded since"
    );
    let kernel = crate::watch::kernel_writing(pool, 8);
    assert_eq!(
        crate::watch::guard_soft_aliases(heap, heap + PAGE),
        vec![(heap, false, false)]
    );
    // An asking while the view cannot be guarded leaves the page to be
    // looked at again once a frame, whether anyone asks or not (a
    // texture picked by index asks nothing after its upload); then,
    // guarded, it is stamped and told, and leaves the set.
    let asked = crate::watch::writes(heap, heap + PAGE, true).unwrap();
    assert!(PENDING.lock().unwrap().contains_key(&page));
    drop(kernel);
    look_again();
    assert!(
        stamp_of(page).is_some_and(|w| w > asked.0),
        "told once guarded"
    );
    assert!(!PENDING.lock().unwrap().contains_key(&page));
    assert!(crate::watch::guard_soft_aliases(heap, heap + PAGE).is_empty());

    crate::watch::title_memory_unmapping(heap, 2 * PAGE);
    title_memory_soft(heap, PAGE, false);
    crate::watch::title_memory_unmapping(pool, 2 * PAGE);
    // SAFETY: ours, and nothing uses them any more.
    unsafe {
        UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
            Value: pool as *mut _,
        });
        CloseHandle(section);
        VirtualFree(heap as *mut _, 0, MEM_RELEASE);
    }
}

/// Threads that write the pool's pages (faulting on the guards set there
/// on the table pages' behalf) and ask about the heap's table pages at
/// the same time, some under renderer port #6 and some not, some the
/// quick way (`VICTORY_SOFT_GUARD_QUICK`) and some as before: whoever
/// wrote a page before asking is told of that write, by its own asking
/// or by one that guarded the pool again after it. (The quick way takes
/// no claim of a view it finds guarded already; a fault opening it beside
/// the look must still reach the next asking.) Some askings about the
/// pool's own memory come between, which guard it again for its own
/// copies and stamp nothing of the table
/// (`writes_through_a_view_another_asking_guarded_again_are_still_taken`):
/// then the pending set is the only record of the write, and the frame's
/// look, which runs beside on a thread of its own, must not lose it.
/// (It failed 5 runs in 40 once that came in: another test emptied the
/// whole set, the stress test's pages with its own. Each test now takes
/// out only its own page.)
#[test]
fn no_write_through_the_pool_is_lost_between_askers() {
    let _one = crate::watch::one_test_at_a_time();
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEM_RELEASE, MEM_RESERVE,
        MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READWRITE, UnmapViewOfFile,
        VirtualAlloc, VirtualFree,
    };
    const PAGES: usize = 8;
    const THREADS: usize = 8;
    use_soft_pages(SoftHooks {
        read_write: fake_read_write,
        fault: fake_fault,
    });
    // SAFETY: a pagefile-backed section of our own, a view of all of it
    // (the pool) and a reservation (the heap the table shows it at).
    let (section, pool, heap) = unsafe {
        let section = CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            (PAGES * PAGE) as u32,
            std::ptr::null(),
        );
        assert!(!section.is_null());
        let pool = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGES * PAGE).Value as usize;
        let heap =
            VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert!(pool != 0 && heap != 0);
        (section, pool, heap)
    };
    crate::inplace::title_memory_view(pool, PAGES * PAGE, section as usize, 0);
    for k in 0..PAGES {
        FAKE.lock()
            .unwrap()
            .get_or_insert_with(Default::default)
            .insert(heap + k * PAGE, vec![0; PAGE]);
    }
    crate::watch::title_memory_unmapping(heap, PAGES * PAGE);
    title_memory_soft(heap, PAGES * PAGE, true);
    crate::watch::title_memory_remapped(heap, PAGES * PAGE);
    crate::inplace::title_memory_view(heap, PAGES * PAGE, section as usize, 0);
    // The frame's look ([`each_frame`], the texture pass's thread) runs
    // beside the askers here, all the time; no other test's runs beside
    // (they take the set's pages out and put them back as they assert).
    let _alone = LOOKS_AGAIN.lock().unwrap_or_else(|e| e.into_inner());
    for mode in [2u8, 3, 1, 0] {
        let writing = std::sync::atomic::AtomicUsize::new(THREADS);
        let writing = &writing;
        std::thread::scope(|s| {
            s.spawn(move || {
                while writing.load(Ordering::Acquire) > 0 {
                    look_again();
                    std::thread::yield_now();
                }
            });
            for t in 0..THREADS {
                s.spawn(move || {
                    struct Done<'a>(&'a std::sync::atomic::AtomicUsize);
                    impl Drop for Done<'_> {
                        fn drop(&mut self) {
                            self.0.fetch_sub(1, Ordering::Release);
                        }
                    }
                    let _done = Done(writing);
                    crate::watch::PORT_GUARD_IN_TEST.set(t % 2 == 1);
                    // 0: all quick, with no lock first; 1: every other
                    // thread as before, and of the quick ones every
                    // other under the lock; 2: all as before; 3: all
                    // quick, under the lock.
                    crate::watch::SOFT_QUICK_OFF_IN_TEST
                        .set(mode == 2 || mode == 1 && t % 4 < 2);
                    crate::watch::SOFT_FREE_OFF_IN_TEST
                        .set(mode == 3 || mode == 1 && t % 8 >= 6);
                    // Of the quick ones with no lock, some skipping the
                    // pages noted quiet, some looking at each.
                    crate::watch::SOFT_QUIET_OFF_IN_TEST.set(mode == 0 && t % 3 == 0);
                    let mut last = [0u64; PAGES];
                    let mut seed = t as u64 * 7919 + u64::from(mode) * 104_729 + 1;
                    let mut next = |n: usize| {
                        seed = seed
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for _ in 0..400 {
                        let page = next(PAGES);
                        let from = page - next(page.min(3) + 1);
                        let to = page + 1 + next((PAGES - page).min(3));
                        // SAFETY: the pool is mapped read-write (read-only
                        // by a guard of ours at times, which the fault
                        // opens); each thread its own word.
                        unsafe {
                            ((pool + page * PAGE + t * 8) as *mut u64).write_volatile(1)
                        };
                        // (The page was taken whole at asking `last`.)
                        assert_ne!(
                            crate::watch::nothing_new_quick(
                                heap + page * PAGE,
                                heap + (page + 1) * PAGE,
                                last[page]
                            ),
                            Some(true),
                            "mode {mode}, page {page}"
                        );
                        // At times an ordinary asking about the pool's own
                        // memory comes between, which guards the views
                        // again knowing nothing of the table.
                        if next(4) == 0 {
                            let _ = crate::watch::writes(
                                pool + from * PAGE,
                                pool + to * PAGE,
                                true,
                            );
                        }
                        let (now, written) =
                            crate::watch::writes(heap + from * PAGE, heap + to * PAGE, true)
                                .expect("the table's");
                        let number = written
                            .iter()
                            .find(|w| w.0 == heap / PAGE + page)
                            .map_or(0, |w| w.1);
                        assert!(
                            number > last[page],
                            "mode {mode}, page {page}: {number} is not after {}",
                            last[page]
                        );
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
    }
    crate::watch::title_memory_unmapping(heap, PAGES * PAGE);
    title_memory_soft(heap, PAGES * PAGE, false);
    crate::watch::title_memory_unmapping(pool, PAGES * PAGE);
    // SAFETY: ours, and nothing uses them any more.
    unsafe {
        UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
            Value: pool as *mut _,
        });
        CloseHandle(section);
        VirtualFree(heap as *mut _, 0, MEM_RELEASE);
    }
}

/// Files read into the pool (the kernel writes it) beside askings about
/// the table's pages, which guard the pool's on their behalf, and about
/// the pool's own: no read meets a read-only page, and each is told to
/// who asks about the table's page after it.
#[test]
fn no_read_into_the_pool_meets_a_guard() {
    use std::os::windows::fs::FileExt;
    use std::sync::atomic::AtomicUsize;
    let _one = crate::watch::one_test_at_a_time();
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEM_RELEASE, MEM_RESERVE,
        MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READWRITE, UnmapViewOfFile,
        VirtualAlloc, VirtualFree,
    };
    const PAGES: usize = 8;
    const READERS: usize = 4;
    use_soft_pages(SoftHooks {
        read_write: fake_read_write,
        fault: fake_fault,
    });
    // SAFETY: a pagefile-backed section of our own, a view of all of it
    // (the pool) and a reservation (the heap the table shows it at).
    let (section, pool, heap) = unsafe {
        let section = CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            (PAGES * PAGE) as u32,
            std::ptr::null(),
        );
        assert!(!section.is_null());
        let pool = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGES * PAGE).Value as usize;
        let heap =
            VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert!(pool != 0 && heap != 0);
        (section, pool, heap)
    };
    crate::watch::title_memory_remapped(pool, PAGES * PAGE);
    crate::inplace::title_memory_view(pool, PAGES * PAGE, section as usize, 0);
    for k in 0..PAGES {
        FAKE.lock()
            .unwrap()
            .get_or_insert_with(Default::default)
            .insert(heap + k * PAGE, vec![0; PAGE]);
    }
    crate::watch::title_memory_unmapping(heap, PAGES * PAGE);
    title_memory_soft(heap, PAGES * PAGE, true);
    crate::watch::title_memory_remapped(heap, PAGES * PAGE);
    crate::inplace::title_memory_view(heap, PAGES * PAGE, section as usize, 0);
    let _alone = LOOKS_AGAIN.lock().unwrap_or_else(|e| e.into_inner());
    let (met, reads, left) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(READERS));
    let (met, reads, left) = (&met, &reads, &left);
    struct Done<'a>(&'a AtomicUsize);
    impl Drop for Done<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }
    let rng = |seed: u64| {
        let mut seed = seed * 7919 + 1;
        move |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        }
    };
    std::thread::scope(|s| {
        s.spawn(move || {
            crate::watch::PORT_GUARD_IN_TEST.set(true);
            while left.load(Ordering::SeqCst) != 0 {
                look_again();
                std::thread::yield_now();
            }
        });
        for t in 0..4usize {
            let mut next = rng(100 + t as u64);
            s.spawn(move || {
                crate::watch::PORT_GUARD_IN_TEST.set(true);
                while left.load(Ordering::SeqCst) != 0 {
                    let at = if t == 0 { pool } else { heap };
                    let from = next(PAGES);
                    let to = from + 1 + next(PAGES - from);
                    assert!(crate::watch::writes(at + from * PAGE, at + to * PAGE, true).is_some());
                    if t == 3 {
                        // SAFETY: the pool's, this thread's own word; a
                        // guard there is opened by the fault.
                        unsafe { ((pool + from * PAGE) as *mut u64).write_volatile(1) };
                    }
                }
            });
        }
        for t in 0..READERS {
            let mut next = rng(t as u64);
            s.spawn(move || {
                let _done = Done(left);
                crate::watch::PORT_GUARD_IN_TEST.set(true);
                let mut file = tempfile::tempfile().unwrap();
                std::io::Write::write_all(&mut file, &[7; 64]).unwrap();
                let mut last = [0u64; PAGES];
                for _ in 0..3000 {
                    let page = next(PAGES);
                    let into = pool + page * PAGE + 4096 * (t + 1);
                    {
                        let _writing = crate::watch::kernel_writing(into, 64);
                        reads.fetch_add(1, Ordering::SeqCst);
                        // SAFETY: the pool's, this thread's alone.
                        let out = unsafe { std::slice::from_raw_parts_mut(into as *mut u8, 64) };
                        if file.seek_read(out, 0).is_err() {
                            met.fetch_add(1, Ordering::SeqCst);
                            continue;
                        }
                    }
                    let (now, written) =
                        crate::watch::writes(heap + page * PAGE, heap + (page + 1) * PAGE, true).expect("the table's");
                    let number = written.iter().find(|w| w.0 == heap / PAGE + page).map_or(0, |w| w.1);
                    assert!(number > last[page], "page {page}: {number} is not after {}", last[page]);
                    last[page] = now;
                }
            });
        }
    });
    crate::watch::title_memory_unmapping(heap, PAGES * PAGE);
    title_memory_soft(heap, PAGES * PAGE, false);
    crate::watch::title_memory_unmapping(pool, PAGES * PAGE);
    // SAFETY: ours, and nothing uses them any more.
    unsafe {
        UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
            Value: pool as *mut _,
        });
        CloseHandle(section);
        VirtualFree(heap as *mut _, 0, MEM_RELEASE);
    }
    println!("reads into the pool that met a guard: {met:?} of {reads:?}");
    assert_eq!(met.load(Ordering::SeqCst), 0, "of {reads:?} reads met a guard");
}

/// A page is noted quiet ([`QUIET`]) while every other view of its
/// physical page is guarded, and not a moment longer: views of the same
/// physical pages mapped (registered with the census, guarded for the
/// table by the askings) and unmapped again all the time, on several
/// threads that write through the views they mapped and ask the table's
/// page at once, beside writers of the pool, the frame's look and askers
/// of ordinary memory. Whatever is written before an asking begins is
/// in its answer.
#[test]
fn no_write_through_views_that_come_and_go_is_lost() {
    let _one = crate::watch::one_test_at_a_time();
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEM_RELEASE, MEM_RESERVE,
        MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READWRITE, UnmapViewOfFile,
        VirtualAlloc, VirtualFree,
    };
    const PAGES: usize = 8;
    use_soft_pages(SoftHooks {
        read_write: fake_read_write,
        fault: fake_fault,
    });
    // SAFETY: a pagefile-backed section of our own, a view of all of it
    // (the pool) and a reservation (the heap the table shows it at).
    let (section, pool, heap) = unsafe {
        let section = CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            (PAGES * PAGE) as u32,
            std::ptr::null(),
        );
        assert!(!section.is_null());
        let pool = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGES * PAGE).Value as usize;
        let heap =
            VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert!(pool != 0 && heap != 0);
        (section, pool, heap)
    };
    crate::inplace::title_memory_view(pool, PAGES * PAGE, section as usize, 0);
    for k in 0..PAGES {
        FAKE.lock()
            .unwrap()
            .get_or_insert_with(Default::default)
            .insert(heap + k * PAGE, vec![0; PAGE]);
    }
    crate::watch::title_memory_unmapping(heap, PAGES * PAGE);
    title_memory_soft(heap, PAGES * PAGE, true);
    crate::watch::title_memory_remapped(heap, PAGES * PAGE);
    crate::inplace::title_memory_view(heap, PAGES * PAGE, section as usize, 0);
    let _alone = LOOKS_AGAIN.lock().unwrap_or_else(|e| e.into_inner());
    let done = std::sync::atomic::AtomicUsize::new(0);
    let done = &done;
    // The mappers unmap here, one at a time, as the runtime does holding
    // its lock over the change.
    static CHANGE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let section_at = section as usize;
    std::thread::scope(|s| {
        s.spawn(move || {
            while done.load(Ordering::Acquire) < 8 {
                look_again();
                std::thread::yield_now();
            }
        });
        // Askers of the pool's own memory, and writers of it.
        for t in 0..5usize {
            s.spawn(move || {
                struct Done<'a>(&'a std::sync::atomic::AtomicUsize);
                impl Drop for Done<'_> {
                    fn drop(&mut self) {
                        self.0.fetch_add(1, Ordering::Release);
                    }
                }
                let _done = Done(done);
                crate::watch::PORT_GUARD_IN_TEST.set(true);
                crate::watch::SOFT_QUIET_OFF_IN_TEST.set(t == 4);
                let mut last = [0u64; PAGES];
                let mut seed = t as u64 * 7919 + 17;
                let mut next = |n: usize| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (seed >> 33) as usize % n
                };
                for _ in 0..1500 {
                    let page = next(PAGES);
                    let from = page - next(page.min(3) + 1);
                    let to = page + 1 + next((PAGES - page).min(3));
                    // SAFETY: the pool is mapped read-write (read-only by
                    // a guard of ours at times, which the fault opens);
                    // each thread its own word.
                    unsafe { ((pool + page * PAGE + t * 8) as *mut u64).write_volatile(1) };
                    assert_ne!(
                        crate::watch::nothing_new_quick(heap + page * PAGE, heap + (page + 1) * PAGE, last[page]),
                        Some(true),
                        "page {page}"
                    );
                    if next(4) == 0 {
                        let _ = crate::watch::writes(pool + from * PAGE, pool + to * PAGE, true);
                    }
                    let (now, written) =
                        crate::watch::writes(heap + from * PAGE, heap + to * PAGE, true).expect("the table's");
                    let number = written.iter().find(|w| w.0 == heap / PAGE + page).map_or(0, |w| w.1);
                    assert!(number > last[page], "page {page}: {number} is not after {}", last[page]);
                    for l in &mut last[from..to] {
                        *l = now;
                    }
                }
            });
        }
        // Mappers: a view of one page, written, asked about, gone again.
        for t in 0..3usize {
            s.spawn(move || {
                struct Done<'a>(&'a std::sync::atomic::AtomicUsize);
                impl Drop for Done<'_> {
                    fn drop(&mut self) {
                        self.0.fetch_add(1, Ordering::Release);
                    }
                }
                let _done = Done(done);
                crate::watch::PORT_GUARD_IN_TEST.set(true);
                let section = section_at;
                let mut last = [0u64; PAGES];
                for round in 0..250usize {
                    let page = (round * 5 + t * 3) % PAGES;
                    let at = {
                        let _change = CHANGE.lock().unwrap_or_else(|e| e.into_inner());
                        // SAFETY: a view of one page of the section.
                        let at = unsafe {
                            MapViewOfFile(section as _, FILE_MAP_WRITE, 0, (page * PAGE) as u32, PAGE).Value as usize
                        };
                        assert_ne!(at, 0);
                        crate::inplace::title_memory_view(at, PAGE, section, (page * PAGE) as u64);
                        at
                    };
                    for _ in 0..3 {
                        // SAFETY: as above (read-only by a guard of ours at
                        // times); the mapper's own word.
                        unsafe { ((at + 1024 + t * 8) as *mut u64).write_volatile(round as u64) };
                        assert_ne!(
                            crate::watch::nothing_new_quick(heap + page * PAGE, heap + (page + 1) * PAGE, last[page]),
                            Some(true),
                            "mapped, page {page}"
                        );
                        let (now, written) =
                            crate::watch::writes(heap + page * PAGE, heap + (page + 1) * PAGE, true).expect("the table's");
                        let number = written.iter().find(|w| w.0 == heap / PAGE + page).map_or(0, |w| w.1);
                        assert!(number > last[page], "mapped, page {page}: {number} is not after {}", last[page]);
                        last[page] = now;
                    }
                    let _change = CHANGE.lock().unwrap_or_else(|e| e.into_inner());
                    crate::watch::title_memory_unmapping(at, PAGE);
                    // SAFETY: mapped above, told unmapped, and nothing else
                    // uses it but a guard that then finds it gone.
                    unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut _ }) };
                }
            });
        }
    });
    crate::watch::title_memory_unmapping(heap, PAGES * PAGE);
    title_memory_soft(heap, PAGES * PAGE, false);
    crate::watch::title_memory_unmapping(pool, PAGES * PAGE);
    // SAFETY: ours, and nothing uses them any more.
    unsafe {
        UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
            Value: pool as *mut _,
        });
        CloseHandle(section);
        VirtualFree(heap as *mut _, 0, MEM_RELEASE);
    }
}

/// A table page all of whose other views are guarded is noted quiet, and
/// askings about it answer from its bits ([`QUIET`], `VICTORY_SOFT_KNOWN`)
/// until something changes: a write through the pool, a write we were
/// told of, the kernel's, a view of the page mapped (also when it is shown
/// in very many places, where the other views are not opened by the
/// mapping), the page taken out of the table, or another table page of the
/// same physical page mapped by a fault. Each is seen by the next look.
#[test]
fn a_quiet_table_page_has_nothing_new_until_something_is_written() {
    let _one = crate::watch::one_test_at_a_time();
    let _alone = LOOKS_AGAIN.lock().unwrap_or_else(|e| e.into_inner());
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEM_RELEASE, MEM_RESERVE,
        MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READWRITE, UnmapViewOfFile,
        VirtualAlloc, VirtualFree,
    };
    use_soft_pages(SoftHooks {
        read_write: fake_read_write,
        fault: fake_fault,
    });
    crate::watch::PORT_GUARD_IN_TEST.set(true);
    // Two physical pages: the pool, a view of both; two reservations
    // (the heap, and another) the table shows the first page at.
    // SAFETY: a pagefile-backed section of our own and plain reservations.
    let (section, pool, heap, other) = unsafe {
        let section = CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            (2 * PAGE) as u32,
            std::ptr::null(),
        );
        assert!(!section.is_null());
        let pool = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * PAGE).Value as usize;
        let heap = VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        let other = VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert!(pool != 0 && heap != 0 && other != 0);
        (section, pool, heap, other)
    };
    crate::inplace::title_memory_view(pool, 2 * PAGE, section as usize, 0);
    let shown = |at: usize| {
        FAKE.lock()
            .unwrap()
            .get_or_insert_with(Default::default)
            .insert(at, vec![0; PAGE]);
        crate::watch::title_memory_unmapping(at, PAGE);
        title_memory_soft(at, PAGE, true);
        crate::watch::title_memory_remapped(at, PAGE);
        crate::inplace::title_memory_view(at, PAGE, section as usize, 0);
    };
    shown(heap);
    shown(other);
    let page = heap / PAGE;
    let quiet = || QUIET.get(page);
    let known = |ranged| crate::watch::nothing_new_quick(heap, heap + PAGE, ranged);
    // Asked: taken as of `now`, and its views guarded (the answer of the
    // first asking may tell them opened).
    let ask = || crate::watch::writes(heap, heap + PAGE, true).expect("the table's").0;
    ask();
    let ranged = ask();
    assert!(quiet(), "guarded everywhere");
    assert_eq!(known(ranged), Some(true));
    assert_eq!(known(ranged), Some(true), "still");
    assert_eq!(known(ranged - 1), Some(true), "also as of the asking before");

    // A write through the pool.
    // SAFETY: the pool is mapped read-write (read-only by a guard of ours,
    // which the fault opens).
    unsafe { (pool as *mut u64).write_volatile(1) };
    assert!(!quiet());
    assert_eq!(known(ranged), Some(false));
    let ranged = {
        let (now, written) = crate::watch::writes(heap, heap + PAGE, true).unwrap();
        assert!(written.iter().any(|w| w.0 == page && w.1 > ranged));
        now
    };
    // (The pool's page was open when it was asked: guarded again.)
    let ranged = ranged.max(ask());
    assert!(quiet());
    assert_eq!(known(ranged), Some(true));

    // A write we were told of.
    crate::watch::writing(pool + 64, 8);
    assert_eq!(known(ranged), Some(false));
    ask();
    let ranged = ask();
    assert_eq!(known(ranged), Some(true));

    // Writes of the kernel's: it may write while we are told of it.
    let kernel = crate::watch::kernel_writing(pool, 8);
    assert_eq!(known(ranged), Some(false));
    drop(kernel);
    ask();
    let ranged = ask();
    assert_eq!(known(ranged), Some(true));

    // Another view of the page mapped: opened by it, so known of.
    // SAFETY: a view of the section's first page.
    let view = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE).Value as usize };
    crate::inplace::title_memory_view(view, PAGE, section as usize, 0);
    assert_eq!(known(ranged), Some(false));
    ask();
    let ranged = ask();
    assert_eq!(known(ranged), Some(true));
    // SAFETY: mapped read-write, read-only by our guard.
    unsafe { ((view + 8) as *mut u64).write_volatile(2) };
    assert_eq!(known(ranged), Some(false));
    ask();
    let ranged = ask();
    assert_eq!(known(ranged), Some(true));
    crate::watch::title_memory_unmapping(view, PAGE);
    // SAFETY: mapped above.
    unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ }) };
    ask();
    let ranged = ask();
    assert_eq!(known(ranged), Some(true));

    // Views past [`crate::watch::MANY_VIEWS`] are not opened by another
    // being mapped (`views_mapped` leaves them): the census alone tells.
    let mut many: Vec<usize> = Vec::new();
    for _ in 0..crate::watch::MANY_VIEWS + 4 {
        // SAFETY: as above.
        let at = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE).Value as usize };
        assert_ne!(at, 0);
        crate::inplace::title_memory_view(at, PAGE, section as usize, 0);
        many.push(at);
    }
    ask();
    let ranged = {
        let mut ranged = ask();
        for _ in 0..8 {
            ranged = ask();
            if quiet() {
                break;
            }
        }
        assert!(quiet(), "guarded in all its places");
        ranged
    };
    // SAFETY: as above.
    let late = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE).Value as usize };
    crate::inplace::title_memory_view(late, PAGE, section as usize, 0);
    assert!(!quiet(), "a view the page's guards do not know");
    assert_eq!(known(ranged), Some(false));
    // SAFETY: mapped read-write, and not guarded yet: no fault.
    unsafe { ((late + 16) as *mut u64).write_volatile(3) };
    let answer = crate::watch::writes(heap, heap + PAGE, true).unwrap();
    assert!(answer.1.iter().any(|w| w.0 == page && w.1 > ranged), "the write through it is told");
    many.push(late);

    for at in many {
        crate::watch::title_memory_unmapping(at, PAGE);
        // SAFETY: mapped above.
        unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut _ }) };
    }
    ask();
    let ranged = ask();
    assert!(quiet() && known(ranged) == Some(true));

    // Another table page of the same physical page becomes a view of its
    // own: no longer counted as guarded.
    let offset = 0u64;
    title_memory_soft_mapped(other, PAGE, section as usize, offset);
    assert!(!SOFT.get(other / PAGE));
    assert!(!quiet(), "its other view is a plain one now");
    // (The fault mapped it: a mapping of ours stands in.)
    ask();
    let ranged = ask();
    let _ = ranged;

    // Taken out of the table and put back.
    crate::watch::title_memory_unmapping(heap, PAGE);
    title_memory_soft(heap, PAGE, false);
    assert!(!quiet());
    assert_eq!(known(ranged), Some(false), "not the table's any more, and not known by its bits");
    title_memory_soft(heap, PAGE, true);
    assert!(!quiet());
    assert_eq!(known(ranged), Some(false), "new to the table: its stamp is newer");
    title_memory_soft(heap, PAGE, false);
    title_memory_soft(other, PAGE, false);

    // Put here alone, what notes a page quiet must find it so under its
    // lock, and the page in the table.
    let far = 0x7a00_0000_0000usize / PAGE;
    note_quiet(far, || true);
    assert!(!QUIET.get(far), "not in the table");
    SOFT.set(far, true);
    note_quiet(far, || false);
    assert!(!QUIET.get(far), "not guarded");
    note_quiet(far, || true);
    assert!(QUIET.get(far));
    quiet_lost(&[far]);
    assert!(!QUIET.get(far));
    SOFT.set(far, false);

    // (The census forgets `other` too: another test's section may have
    // this one's handle.)
    crate::watch::title_memory_unmapping(heap, PAGE);
    crate::watch::title_memory_unmapping(other, PAGE);
    crate::watch::title_memory_unmapping(pool, 2 * PAGE);
    // SAFETY: ours, and nothing uses them any more.
    unsafe {
        UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: pool as *mut _ });
        CloseHandle(section);
        VirtualFree(heap as *mut _, 0, MEM_RELEASE);
        VirtualFree(other as *mut _, 0, MEM_RELEASE);
    }
    crate::watch::PORT_GUARD_IN_TEST.set(false);
}

/// Bits by words are what the pages say one by one, and the guards'
/// answer put together with the stamps the same as by an ordered map.
#[test]
fn words_and_merged_answers_are_as_before() {
    let _one = crate::watch::one_test_at_a_time();
    static BITS: Bits = Bits::new();
    let base = 0x7b00_0000usize;
    let mut seed = 99u64;
    let mut next = |n: usize| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as usize % n
    };
    for _ in 0..400 {
        BITS.set(base + next(1000), next(3) != 0);
        let first = base + next(1000);
        let last = first + next(300);
        let each = (first..last).any(|p| BITS.get(p));
        assert_eq!(BITS.any_in(first, last), each);
        assert_eq!(BITS.all_in(first, last), first < last && (first..last).all(|p| BITS.get(p)));
    }
    assert!(!BITS.any_in(1 << 40, 1 << 47));
    assert!(!BITS.all_in(5, 5));

    let soft = base * PAGE;
    for round in 0..20 {
        let mut pages: Vec<(usize, u64)> = Vec::new();
        let mut stamped: Vec<usize> = Vec::new();
        for k in 0..200 {
            if next(3) == 0 {
                pages.push((base + k, 1 + next(50) as u64));
            }
            if next(4) == 0 {
                stamped.push(base + k);
            }
        }
        {
            let mut stamps = STAMPS.write().unwrap_or_else(|e| e.into_inner());
            for &p in &stamped {
                stamps.insert(p, 30 + round);
            }
        }
        let mut want: std::collections::BTreeMap<usize, u64> = pages.iter().copied().collect();
        for &p in &stamped {
            let at = want.entry(p).or_insert(0);
            *at = (*at).max(30 + round);
        }
        let (now, got) = merge(soft, soft + 200 * PAGE, (77, pages));
        assert_eq!(now, 77);
        assert_eq!(got, want.into_iter().collect::<Vec<_>>());
        let mut stamps = STAMPS.write().unwrap_or_else(|e| e.into_inner());
        for p in stamped {
            stamps.remove(&p);
        }
    }
}

/// The askings remember each table page's other address
/// (`crate::inplace::alias_of`, `VICTORY_SOFT_GUARD_FREE`). A second view
/// of the same physical page mapped after that is guarded at the next
/// asking all the same, and a write through it is a change of the table's
/// page; once it is unmapped again, the first view alone is looked at.
/// (Had the remembered address stayed, the new view would never have been
/// guarded, and the write through it never told.)
#[test]
fn a_view_mapped_after_the_table_page_was_looked_at_is_guarded_too() {
    let _one = crate::watch::one_test_at_a_time();
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEM_RELEASE, MEM_RESERVE,
        MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READWRITE, UnmapViewOfFile,
        VirtualAlloc, VirtualFree,
    };
    use_soft_pages(SoftHooks {
        read_write: fake_read_write,
        fault: fake_fault,
    });
    // SAFETY: a pagefile-backed section of our own, two views of it and
    // a reservation (the heap the table shows it at).
    let (section, pool, heap) = unsafe {
        let section = CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            PAGE as u32,
            std::ptr::null(),
        );
        assert!(!section.is_null());
        let pool = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE).Value as usize;
        let heap = VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert!(pool != 0 && heap != 0);
        (section, pool, heap)
    };
    crate::inplace::title_memory_view(pool, PAGE, section as usize, 0);
    FAKE.lock()
        .unwrap()
        .get_or_insert_with(Default::default)
        .insert(heap, vec![0; PAGE]);
    crate::watch::title_memory_unmapping(heap, PAGE);
    title_memory_soft(heap, PAGE, true);
    crate::watch::title_memory_remapped(heap, PAGE);
    crate::inplace::title_memory_view(heap, PAGE, section as usize, 0);
    let page = heap / PAGE;
    let newer = |answer: &(u64, Vec<(usize, u64)>), than: u64| {
        answer.1.iter().any(|&(p, w)| p == page && w > than)
    };
    assert_eq!(
        crate::inplace::alias_of(heap),
        crate::inplace::Alias::One(pool)
    );
    let _ = crate::watch::writes(heap, heap + PAGE, true).expect("the table's");
    let calm = crate::watch::writes(heap, heap + PAGE, true).unwrap();

    // A second view of the page, mapped now.
    // SAFETY: a view of our section.
    let second = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE) }.Value as usize;
    assert_ne!(second, 0);
    crate::watch::title_memory_remapped(second, PAGE);
    crate::inplace::title_memory_view(second, PAGE, section as usize, 0);
    assert_eq!(crate::inplace::alias_of(heap), crate::inplace::Alias::Many);
    // The next asking guards it (and takes what the mapping told).
    let mapped = crate::watch::writes(heap, heap + PAGE, true).unwrap();
    let _ = calm;
    let quiet = crate::watch::writes(heap, heap + PAGE, true).unwrap();
    assert!(!newer(&quiet, mapped.0), "nothing new");
    // SAFETY: mapped read-write (read-only by a guard of ours, which the
    // fault opens).
    unsafe { (second as *mut u64).write_volatile(0x5eed) };
    let after = crate::watch::writes(heap, heap + PAGE, true).unwrap();
    assert!(
        newer(&after, quiet.0),
        "a write through a view mapped after the page was looked at is a change of it"
    );

    // Unmapped again: the first view alone.
    {
        let _changing = crate::watch::title_memory_remapping();
        crate::watch::title_memory_unmapping(second, PAGE);
        // SAFETY: our view, nothing uses it any more.
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                Value: second as *mut _,
            })
        };
    }
    assert_eq!(
        crate::inplace::alias_of(heap),
        crate::inplace::Alias::One(pool)
    );
    let _ = crate::watch::writes(heap, heap + PAGE, true).unwrap();
    let calm = crate::watch::writes(heap, heap + PAGE, true).unwrap();
    // SAFETY: as above.
    unsafe { (pool as *mut u64).write_volatile(0xfeed) };
    let after = crate::watch::writes(heap, heap + PAGE, true).unwrap();
    assert!(newer(&after, calm.0), "and through the first one still");

    crate::watch::title_memory_unmapping(heap, PAGE);
    title_memory_soft(heap, PAGE, false);
    crate::watch::title_memory_unmapping(pool, PAGE);
    // SAFETY: ours, and nothing uses them any more.
    unsafe {
        UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
            Value: pool as *mut _,
        });
        CloseHandle(section);
        VirtualFree(heap as *mut _, 0, MEM_RELEASE);
    }
}

/// A write through the pool opens its view, and the heap's table page
/// waits to be taken again when the view is read-only once more
/// ([`Seen::Opening`]). The view may be made read-only by someone else
/// first: an ordinary asking about memory at the pool itself (a copy of
/// it, or one of another view of the same pages, whose guards cover
/// every view), which knows nothing of the table. The next asking about
/// the heap's page, and the next frame's look, then found every view
/// read-only and noted nothing: what the title wrote while the view was
/// open never reached the heap's copies, nor the texture pass.
#[test]
fn writes_through_a_view_another_asking_guarded_again_are_still_taken() {
    let _one = crate::watch::one_test_at_a_time();
    let _alone = LOOKS_AGAIN.lock().unwrap_or_else(|e| e.into_inner());
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEM_RELEASE, MEM_RESERVE,
        MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READWRITE, UnmapViewOfFile,
        VirtualAlloc, VirtualFree,
    };
    use_soft_pages(SoftHooks {
        read_write: fake_read_write,
        fault: fake_fault,
    });
    // SAFETY: a pagefile-backed section of our own, a view of it (the
    // pool) and a reservation (the heap the table shows it at).
    let (section, pool, heap) = unsafe {
        let section = CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            PAGE as u32,
            std::ptr::null(),
        );
        assert!(!section.is_null());
        let pool = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE).Value as usize;
        let heap = VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert!(pool != 0 && heap != 0);
        (section, pool, heap)
    };
    crate::inplace::title_memory_view(pool, PAGE, section as usize, 0);
    FAKE.lock()
        .unwrap()
        .get_or_insert_with(Default::default)
        .insert(heap, vec![0; PAGE]);
    crate::watch::title_memory_unmapping(heap, PAGE);
    title_memory_soft(heap, PAGE, true);
    crate::watch::title_memory_remapped(heap, PAGE);
    crate::inplace::title_memory_view(heap, PAGE, section as usize, 0);
    let page = heap / PAGE;
    let newer = |answer: &(u64, Vec<(usize, u64)>), than: u64| {
        answer.1.iter().any(|&(p, w)| p == page && w > than)
    };
    let word = |k: usize| (pool as *mut u64).wrapping_add(k);

    for (k, by_frame) in [(0usize, false), (1, true)] {
        // A copy of the heap's page takes it; the pool is guarded on its
        // behalf.
        let taken = crate::watch::writes(heap, heap + PAGE, true).expect("the table's");
        let calm = crate::watch::writes(heap, heap + PAGE, true).unwrap();
        assert!(!newer(&calm, taken.0), "nothing new");
        TOLD.lock().unwrap().retain(|&p| p != page);
        // The title writes through the pool: the fault opens the view.
        // SAFETY: mapped read-write (read-only by a guard of ours, which
        // the fault opens).
        unsafe { word(k).write_volatile(0x1234 + k as u64) };
        // An asking about the pool's own memory comes first: the guards
        // make the view read-only again, for the copies there.
        let _ = crate::watch::writes(pool, pool + PAGE, true).expect("view memory");
        if by_frame {
            look_again();
            assert!(
                stamp_of(page).is_some_and(|w| w > calm.0),
                "the frame's look takes what came through the view"
            );
            assert!(
                TOLD.lock().unwrap().contains(&page),
                "and tells the texture pass"
            );
        }
        let after = crate::watch::writes(heap, heap + PAGE, true).unwrap();
        assert!(
            newer(&after, calm.0),
            "a write through the pool, guarded again by another asking, is a change of the heap's page (by the frame: {by_frame})"
        );
        assert!(!PENDING.lock().unwrap().contains_key(&page), "settled");
        let quiet = crate::watch::writes(heap, heap + PAGE, true).unwrap();
        assert!(!newer(&quiet, after.0), "and nothing new after that");
    }

    crate::watch::title_memory_unmapping(heap, PAGE);
    title_memory_soft(heap, PAGE, false);
    crate::watch::title_memory_unmapping(pool, PAGE);
    // SAFETY: ours, and nothing uses them any more.
    unsafe {
        UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
            Value: pool as *mut _,
        });
        CloseHandle(section);
        VirtualFree(heap as *mut _, 0, MEM_RELEASE);
    }
}

/// The invariant (above [`STAMPS`]), source by source: after each way
/// the bytes a table page shows can change, the next asking of a copy of
/// it answers the page as written since the asking before (copies take
/// it again), and the texture pass has been told of it, at once or by
/// the next frame's look ([`each_frame`]).
#[test]
fn every_change_of_a_table_page_reaches_the_copies_and_the_texture_pass() {
    let _one = crate::watch::one_test_at_a_time();
    let _alone = LOOKS_AGAIN.lock().unwrap_or_else(|e| e.into_inner());
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEM_RELEASE, MEM_RESERVE,
        MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READWRITE, UnmapViewOfFile,
        VirtualAlloc, VirtualFree,
    };
    use_soft_pages(SoftHooks {
        read_write: fake_read_write,
        fault: fake_fault,
    });
    // One physical page, at the pool (an ordinary view) and, through the
    // table, at the heap.
    // SAFETY: a pagefile-backed section of our own.
    let section = unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            PAGE as u32,
            std::ptr::null(),
        )
    };
    assert!(!section.is_null());
    // SAFETY: the whole of it.
    let pool = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE) }.Value as usize;
    assert_ne!(pool, 0);
    // SAFETY: a plain reservation of our own.
    let heap =
        unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
    assert_ne!(heap, 0);
    crate::inplace::title_memory_view(pool, PAGE, section as usize, 0);
    FAKE.lock()
        .unwrap()
        .get_or_insert_with(Default::default)
        .insert(heap, vec![0; PAGE]);
    crate::watch::title_memory_unmapping(heap, PAGE);
    title_memory_soft(heap, PAGE, true);
    crate::watch::title_memory_remapped(heap, PAGE);
    crate::inplace::title_memory_view(heap, PAGE, section as usize, 0);
    let page = heap / PAGE;
    let told = || TOLD.lock().unwrap().contains(&page);
    let reaches = |what: &str, change: &dyn Fn()| {
        let before = crate::watch::writes(heap, heap + PAGE, true)
            .expect("the table's")
            .0;
        TOLD.lock().unwrap().retain(|&p| p != page);
        // What was read from here on is known to be there (a texture
        // filled now is shown at the write of its view) ...
        let read_at = crate::watch::next_asking();
        assert!(unchanged_since(heap, PAGE, read_at), "{what}: nothing changed yet");
        change();
        // ... and not any more, before anyone looks again.
        assert!(!unchanged_since(heap, PAGE, read_at), "{what}: what was read before is not what is there");
        look_again();
        let after = crate::watch::writes(heap, heap + PAGE, true).unwrap();
        assert!(
            after.1.iter().any(|&(p, w)| p == page && w > before),
            "{what}: a copy takes the page again"
        );
        assert!(told(), "{what}: the texture pass is told");
    };
    let word = |at: usize, k: usize| (at as *mut u64).wrapping_add(k);
    reaches("a change of mapping", &|| {
        title_memory_soft(heap, PAGE, true)
    });
    reaches(
        "a write told at the table's address (DirectStorage to physical pages)",
        &|| crate::watch::writing(heap + 16, 8),
    );
    reaches("a write told at the pool (a read into the pool)", &|| {
        crate::watch::writing(pool + 16, 8)
    });
    reaches("the title's processor through the pool", &|| {
        // SAFETY: mapped read-write (read-only by a guard of ours, which
        // the fault opens).
        unsafe { word(pool, 3).write_volatile(1) }
    });
    reaches(
        "the kernel through the pool, with nothing told after",
        &|| {
            let kernel = crate::watch::kernel_writing(pool, 64);
            // SAFETY: open while the kernel writes it.
            unsafe { word(pool, 4).write_volatile(2) };
            drop(kernel);
        },
    );
    reaches(
        "the title's processor through the pool while it rests open",
        &|| {
            // SAFETY: as above.
            unsafe { word(pool, 5).write_volatile(3) };
            // An asking meanwhile, then more writes through the open view.
            let _ = crate::watch::writes(heap, heap + PAGE, true);
            // SAFETY: as above.
            unsafe { word(pool, 6).write_volatile(4) };
        },
    );
    reaches("our own write through the table", &|| {
        let bytes = [5u8; 8];
        crate::host::write_mapped((heap + 64) as *mut u8, bytes.as_ptr(), bytes.len());
    });
    reaches("a landing of ours beside the guard", &|| {
        let _ = crate::watch::landed_beside(&[pool / 4096], &[(pool, 8)]);
    });

    // A texture picked by index is filled once and asks nothing after
    // (`texture.rs` `once`): no copy's asking ever guards the pool view
    // for it. Here the pool view is open, nothing is pending, and no
    // asking comes; the fill guards the view, a later write through it
    // faults, and the next frame's look tells the texture pass. (Before:
    // nothing guarded the view, the write went unseen, and the texture
    // stayed as filled: the black buildings, billboards and signs of
    // play-20261128-000452.)
    let kernel = crate::watch::kernel_writing(pool, 8);
    drop(kernel);
    PENDING.lock().unwrap().remove(&page);
    guard_for_upload(heap, heap + PAGE);
    TOLD.lock().unwrap().retain(|&p| p != page);
    // SAFETY: as above.
    unsafe { word(pool, 7).write_volatile(6) };
    assert!(!told(), "not before the write is done");
    look_again();
    assert!(told(), "a write through the pool after a fill once is told");

    crate::watch::title_memory_unmapping(heap, PAGE);
    title_memory_soft(heap, PAGE, false);
    crate::watch::title_memory_unmapping(pool, PAGE);
    // SAFETY: ours, and nothing uses them any more.
    unsafe {
        UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
            Value: pool as *mut _,
        });
        CloseHandle(section);
        VirtualFree(heap as *mut _, 0, MEM_RELEASE);
    }
}

#[test]
fn coming_since_catches_in_flight_and_completed_overlapping_writes() {
    let base = 0x7_0000_0000usize;
    let other = 0x7_1000_0000usize;
    let before = coming_seq();
    assert!(!coming_since(base, base + PAGE, before));

    // Overlapping write that starts and finishes before `coming_since` checks.
    let guard = title_memory_coming(&[(base, PAGE)]);
    assert!(coming(base, base + PAGE));
    assert!(coming_since(base, base + PAGE, before));
    assert!(!coming_since(other, other + PAGE, before));
    drop(guard);

    assert!(!coming(base, base + PAGE));
    assert!(coming_since(base, base + PAGE, before), "must catch write that finished during read");
    assert!(!coming_since(other, other + PAGE, before), "unrelated range must not false-trigger");

    let after = coming_seq();
    assert!(!coming_since(base, base + PAGE, after));
}
