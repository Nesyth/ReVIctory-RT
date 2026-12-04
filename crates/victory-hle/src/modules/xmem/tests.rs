use super::*;

fn query(address: *const c_void) -> BasicInformation {
    // SAFETY: plain data; zero is a valid value.
    let mut info: BasicInformation = unsafe { std::mem::zeroed() };
    // SAFETY: a pseudo handle needs no closing.
    let process = unsafe { GetCurrentProcess() };
    assert_eq!(XMemVirtualQuery(process, address, &mut info), 1);
    info
}

#[test]
fn alloc_honours_alignment_and_frees() {
    for (field, align) in [(0, 16), (4, 16), (0xc, 4096), (0x10, 64 * 1024)] {
        let attributes = field << ALIGNMENT_SHIFT | 1 << 29; // a graphics type
        let p = XMemAlloc(100, attributes);
        assert!(!p.is_null());
        assert_eq!(p as usize % align, 0, "field {field:#x}");
        // SAFETY: 100 bytes were allocated.
        unsafe { p.cast::<u8>().write_bytes(0xab, 100) };
        XMemFree(p, attributes);
    }
    let p = XMemAlloc(4096, ALLOC_32BIT);
    assert!(!p.is_null() && (p as usize) < 1 << 32);
    XMemFree(p, ALLOC_32BIT);
}

#[test]
fn virtual_alloc_meets_console_constraints() {
    const GPU_READ_WRITE: u32 = 0x2000;
    let p = XMemVirtualAlloc(
        std::ptr::null_mut(),
        4 * MIB,
        PAGES_2M | MEM_RESERVE | MEM_COMMIT,
        GRAPHICS | 7 << 12, // 40-bit addresses
        PAGE_READWRITE | GPU_READ_WRITE,
    );
    assert!(!p.is_null());
    assert_eq!(p as usize % (2 * MIB), 0);
    assert!((p as usize) < 1 << 40);
    let info = query(p);
    assert_eq!(info.host.State, MEM_COMMIT);
    assert_eq!(info.host.Protect, PAGE_READWRITE);
    assert_eq!(info.flags & GRAPHICS, GRAPHICS);
    // Write-watched, for the GPU side's copies.
    let (mut found, mut count, mut granularity) = ([0usize; 4], 4, 0);
    // SAFETY: room for `count` addresses.
    let watched = unsafe {
        windows_sys::Win32::System::Memory::GetWriteWatch(
            0,
            p,
            4 * MIB,
            found.as_mut_ptr().cast(),
            &mut count,
            &mut granularity,
        )
    };
    assert_eq!(watched, 0);
    // SAFETY: our own reservation.
    assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
    assert_eq!(query(p).flags, 0);
    // No address field: above the 32-bit range and below 2^40, where
    // the console keeps it.
    let p = XMemVirtualAlloc(
        std::ptr::null_mut(),
        16 << 30,
        MEM_RESERVE,
        GRAPHICS,
        PAGE_NOACCESS,
    );
    assert!(!p.is_null() && (p as usize) >= 1 << 32, "{p:p}");
    assert!((p as usize) + (16 << 30) <= 1 << 40, "{p:p}");
    // SAFETY: our own reservation.
    assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
}

#[test]
fn transfers_shrink_the_title_budget() {
    let mut before = WorkingSet::default();
    assert_eq!(XMemGetWorkingSetStatistics(0x2000_0001, &mut before), 1);
    assert!(before.title_used > 0);
    assert_eq!(XMemTransferMemory(0, 128 * MIB - 1), 1);
    assert_eq!(XMemTransferMemory(2, MIB), 0, "no tools memory");
    let standard = victory_gpu::console::current().title_memory().1;
    assert_eq!(XMemTransferMemory(0, standard), 0, "over budget");
    let mut after = WorkingSet::default();
    XMemGetWorkingSetStatistics(0x2000_0001, &mut after);
    assert_eq!(before.title_limit - after.title_limit, 128 * MIB);
}

#[test]
fn statistics_have_the_console_layout() {
    assert_eq!(size_of::<WorkingSet>(), 0x50);
    assert_eq!(size_of::<BasicInformation>(), 0x40);
    assert_eq!(std::mem::offset_of!(WorkingSet, gpu_optimal_limit), 0x28);
}

#[test]
fn commit_limit_report_includes_request_and_system_commit() {
    let error = std::io::Error::from_raw_os_error(ERROR_COMMITMENT_LIMIT as i32);
    let info = PERFORMANCE_INFORMATION {
        CommitTotal: 512,
        CommitLimit: 768,
        PageSize: 4096,
        ..Default::default()
    };
    let report = commit_limit_message(4 * MIB, "physical pages", &error, Some(&info));
    assert!(report.contains("4194304 bytes of physical pages"));
    assert!(report.contains("2 MiB of 3 MiB in use"));
    let fallback = commit_limit_message(4 * MIB, "virtual memory", &error, None);
    assert!(fallback.contains("4194304 bytes of virtual memory"));
    for report in [&report, &fallback] {
        assert!(report.contains("os error 1455"));
        assert!(report.contains("Windows paging file size"));
    }
    assert!(!fallback.contains("System commit:"));
}

#[test]
fn the_32_bit_heap_gets_its_slices_in_address_order() {
    // As the title's heap: a 32-bit reservation of 64 KiB pages, all of
    // its pages from one call, mapped piece by piece in another order.
    // The title's own kind: reserve and 0x40000, no 64 KiB page bits.
    let base = XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, GRAPHICS | ADDRESS_32BIT, PAGE_NOACCESS);
    assert!(!base.is_null() && (base as usize) < 1 << 32);
    assert!(LOW_RESERVATIONS.lock().unwrap().iter().any(|r| r.0 == base as usize), "the reservation is known");
    let pages = allocate(4);
    let index = |number: usize| page_table().pages.get(&number).map(|s| s.index);
    let at = |page: usize| base.wrapping_byte_add(page * PAGE);
    // The last two pages' place first, from the array's start.
    arrange(at(2) as usize, &pages[..2]);
    assert_eq!(XMemMapPhysicalPages(at(2), 2, pages.as_ptr()), at(2));
    arrange(base as usize, &pages[2..]);
    assert_eq!(XMemMapPhysicalPages(base, 2, pages[2..].as_ptr()), base);
    assert_eq!([index(pages[0]), index(pages[1]), index(pages[2]), index(pages[3])], [Some(2), Some(3), Some(0), Some(1)]);
    // Mapped already: nothing moves any more.
    arrange(base as usize, &pages[..2]);
    assert_eq!(index(pages[0]), Some(2));
    // SAFETY: mapped read-write.
    unsafe { at(3).cast::<u32>().write(7) };
    assert_eq!(XMemMapPhysicalPages(base, 4, std::ptr::null()), base);
    assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
}

#[test]
fn physical_pages_map_alias_and_unmap() {
    let mut pages = [0usize; 3];
    let mut n = 3;
    assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
    assert_eq!(n, 3);
    // Packed into 21 bits as `number >> 4`, as the title keeps them.
    for p in pages {
        assert_eq!((p >> 4 & 0x1f_ffff) << 4, p);
    }
    // Reservations of 64 KiB pages, as titles make them for mapping.
    let reserve = || {
        XMemVirtualAlloc(
            std::ptr::null_mut(),
            3 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        )
    };
    let (a, b) = (reserve(), reserve());
    assert!(!a.is_null() && !b.is_null());
    let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
    assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);

    // The same page at a second address shows the same bytes.
    assert_eq!(
        XMemMapPhysicalPages(at(b, 1), 1, pages[2..].as_ptr()),
        at(b, 1)
    );
    // SAFETY: both pages are mapped read-write.
    unsafe {
        at(a, 2).cast::<u8>().write(7);
        assert_eq!(at(b, 1).cast::<u8>().read(), 7);
        a.cast::<u8>().write(1);
    }
    // Writes into pages (DirectStorage's) show through their views.
    assert!(write_physical(&pages[2..], 1, &[9]));
    // SAFETY: mapped read-write.
    assert_eq!(unsafe { at(b, 1).cast::<u8>().add(1).read() }, 9);

    // Unmapping the middle page keeps its neighbours.
    assert_eq!(
        XMemMapPhysicalPages(at(a, 1), 1, std::ptr::null()),
        at(a, 1)
    );
    assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
    assert_eq!(query(a).host.State, MEM_COMMIT);
    assert_eq!(query(at(a, 2)).host.State, MEM_COMMIT);
    // SAFETY: still mapped.
    assert_eq!(unsafe { at(a, 2).cast::<u8>().read() }, 7);

    // A scattered page lands in the hole.
    let addresses = [at(a, 1)];
    assert_eq!(
        XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, pages.as_ptr()),
        1
    );
    // SAFETY: page 0 is now mapped at both `a` and `a + PAGE`.
    assert_eq!(unsafe { at(a, 1).cast::<u8>().read() }, 1);
    // Page number 0 unmaps.
    assert_eq!(
        XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, [0usize].as_ptr()),
        1
    );
    soft::settled();
    assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
    // The GPU's page-mapping copy: what `a + 2 pages` shows, at `b`.
    assert!(map_alias(b as u64, at(a, 2) as u64, PAGE as u64));
    // SAFETY: mapped read-write.
    assert_eq!(unsafe { b.cast::<u8>().read() }, 7);
    assert!(map_alias(b as u64, 0, PAGE as u64));
    assert_eq!(query(b).host.State, MEM_RESERVE);
    assert!(!map_alias(b as u64, at(a, 1) as u64, PAGE as u64));
    assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    assert_eq!(XMemIsToolsMemAvailable(), 0);
}

/// A thread that reads a mapped page in place, as the GPU side reads a
/// texture, never meets the moment in which the runtime has taken the
/// page's view away to map it again: mapping the same pages at the same
/// address unmaps the view and maps a new one, and without the lock the
/// reader faults on a page "reserved, never committed" (the crashes of
/// runs 71 and 74).
#[test]
fn a_read_in_place_never_meets_the_gap_of_a_remapping() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let mut pages = [0usize; 3];
    let mut n = 3;
    assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
    let a = XMemVirtualAlloc(
        std::ptr::null_mut(),
        3 * PAGE,
        MEM_RESERVE | PAGES_64K,
        0,
        PAGE_READWRITE,
    );
    assert!(!a.is_null());
    assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
    // SAFETY: mapped read-write.
    unsafe { a.cast::<u8>().write(1) };
    let first = a as usize;
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let reader = {
        let stop = stop.clone();
        std::thread::spawn(move || {
            let mut reads = 0u64;
            // (Once at least: the mapping thread may be done before this
            // one's first turn.)
            while reads == 0 || !stop.load(Ordering::Relaxed) {
                let _reading = victory_gpu::title_memory_reading();
                // SAFETY: the page is mapped whenever no change of
                // mapping is under way, and none is while `_reading`
                // is held.
                assert_eq!(unsafe { (first as *const u8).read_volatile() }, 1);
                reads += 1;
            }
            reads
        })
    };
    for _ in 0..2000 {
        // The same pages at the same address: the view goes and comes
        // back, with the same bytes.
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
    }
    stop.store(true, Ordering::Relaxed);
    assert!(reader.join().expect("the reader never faulted") > 0);
    assert_eq!(XMemMapPhysicalPages(a, 3, std::ptr::null()), a);
    assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
}

/// A title thread that reads and writes a page of a view while other
/// pages of the view are unmapped and mapped again, as the console lets
/// it: the page was never given up.
#[test]
fn a_title_thread_goes_on_using_the_rest_of_a_view() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let pages = allocate(4);
    for _ in 0..200 {
        // A new reservation each time: the pieces of a view cut up stay
        // cut up.
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            4 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 4, pages.as_ptr()), a);
        let (first, stop) = (a as usize, AtomicBool::new(false));
        // SAFETY: mapped read-write.
        unsafe { (first as *mut u64).write_volatile(0) };
        std::thread::scope(|s| {
            let title = s.spawn(|| {
                let mut n = 0u64;
                // SAFETY (the block): the first page is the title's all
                // the time; a fault would end the process.
                unsafe {
                    while !stop.load(Ordering::Relaxed) {
                        assert_eq!((first as *const u64).read_volatile(), n);
                        n += 1;
                        (first as *mut u64).write_volatile(n);
                    }
                }
                n
            });
            // SAFETY: as above.
            while !title.is_finished() && unsafe { (first as *const u64).read_volatile() } < 100 {}
            for page in [3, 2, 1] {
                let at = a.wrapping_byte_add(page * PAGE);
                assert_eq!(XMemMapPhysicalPages(at, 1, std::ptr::null()), at);
                assert_eq!(XMemMapPhysicalPages(at, 1, pages[page..].as_ptr()), at);
            }
            stop.store(true, Ordering::Relaxed);
            assert!(title.join().expect("the title's thread never faulted") > 0);
        });
        assert_eq!(XMemMapPhysicalPages(a, 4, std::ptr::null()), a);
    }
    assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
}

/// Page-mapping copies done beside the caller ([`defer_aliases`]) show
/// the pages their sources showed when they were asked for, though the
/// sources show others right after; they are done by [`wait_aliases`];
/// a copy from an address another copy of the call maps is done in the
/// call, as before.
#[test]
fn page_mapping_copies_done_later_show_what_was_asked() {
    let _alone = copier_tests();
    const N: usize = 16;
    let pages = allocate(2 * N);
    let a = XMemVirtualAlloc(std::ptr::null_mut(), 3 * N * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
    let at = |k: usize| (a + k * PAGE) as *mut c_void;
    let first = |k: usize| at(k).cast::<u64>();
    // The pool (0..N) shows pages 0..N, each marked.
    let to: Vec<*mut c_void> = (0..N).map(at).collect();
    assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), N, pages.as_ptr()), 1);
    for i in 0..N {
        // SAFETY: mapped read-write.
        unsafe { first(i).write(100 + i as u64) };
    }
    // Copied to N..2N later; the pool shows the other pages at once.
    assert!(defer_aliases(&[(at(N) as u64, a as u64, (N * PAGE) as u64)]));
    assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), N, pages[N..].as_ptr()), 1);
    for i in 0..N {
        // SAFETY: as above.
        unsafe { first(i).write(900 + i as u64) };
    }
    wait_aliases();
    assert!(aliases_done() >= aliases_asked());
    for i in 0..N {
        // SAFETY: mapped by the copy.
        assert_eq!(unsafe { first(N + i).read() }, 100 + i as u64, "the page its source showed when asked");
    }
    // A copy from what the same call maps: in the call.
    let half = (N / 2 * PAGE) as u64;
    let (to1, to2) = (at(2 * N) as u64, at(2 * N) as u64 + half);
    assert!(defer_aliases(&[(to1, a as u64, half), (to2, to1, half)]));
    for k in 0..N / 2 {
        // SAFETY: mapped by the copies.
        unsafe {
            assert_eq!(first(2 * N + k).read(), 900 + k as u64);
            assert_eq!(first(2 * N + N / 2 + k).read(), 900 + k as u64);
        }
    }
    // Unmapped, later too.
    assert!(defer_aliases(&[(at(N) as u64, 0, (2 * N * PAGE) as u64)]));
    wait_aliases();
    assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), N, std::ptr::null()), 1);
    assert_eq!(XMemFreePhysicalPages(2 * N, pages.as_ptr()), 1);
}

/// Page-mapping copies of runs of pages map each run as one view (cut out
/// of the title's placeholder the first time, joined from the pieces of
/// earlier views after), show what their sources showed, and leave pages
/// changed one by one later right, the rest of the view included.
#[test]
fn copies_of_runs_of_pages_are_one_view_each() {
    let _alone = copier_tests();
    const N: usize = 12;
    let pages = allocate(2 * N);
    let a = XMemVirtualAlloc(std::ptr::null_mut(), 3 * N * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
    let at = |k: usize| (a + k * PAGE) as *mut c_void;
    let first = |k: usize| at(k).cast::<u64>();
    let views_in = |from: usize, to: usize| physical().views.range(a + from * PAGE..a + to * PAGE).count();
    // (With VICTORY_MAP_RUNS=0 a view per page: only what the pages show is
    // looked at.)
    let runs_on = map_runs();
    // The pool (0..2N) shows pages 0..2N, each marked.
    let to: Vec<*mut c_void> = (0..2 * N).map(at).collect();
    assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), 2 * N, pages.as_ptr()), 1);
    for i in 0..2 * N {
        // SAFETY: mapped read-write.
        unsafe { first(i).write(100 + i as u64) };
    }
    let runs = RUNS[0].load(Ordering::Relaxed);
    // Pool pages 0..N copied to 2N..3N: one view, cut out of the
    // reservation's placeholder.
    assert!(defer_aliases(&[(at(2 * N) as u64, a as u64, (N * PAGE) as u64)]));
    wait_aliases();
    assert!(!runs_on || views_in(2 * N, 3 * N) == 1);
    assert!(!runs_on || RUNS[0].load(Ordering::Relaxed) > runs);
    for i in 0..N {
        // SAFETY: mapped by the copy.
        assert_eq!(unsafe { first(2 * N + i).read() }, 100 + i as u64);
    }
    // Pages N..2N copied over the same addresses: the view goes, its
    // placeholder takes the new one (an unmapping and a mapping, maybe a
    // commit, where page by page took two calls a page or more).
    let calls = || CALLS.iter().map(|c| c.load(Ordering::Relaxed)).sum::<u64>();
    let before = calls();
    assert!(defer_aliases(&[(at(2 * N) as u64, at(N) as u64, (N * PAGE) as u64)]));
    wait_aliases();
    assert!(!runs_on || views_in(2 * N, 3 * N) == 1);
    // (Other tests map side by side: said, not checked.)
    println!("{} calls for {N} pages", calls() - before);
    for i in 0..N {
        // SAFETY: as above.
        assert_eq!(unsafe { first(2 * N + i).read() }, 100 + (N + i) as u64);
    }
    // One page in the middle from elsewhere: the view is cut around it.
    assert!(defer_aliases(&[(at(2 * N + 5) as u64, a as u64, PAGE as u64)]));
    wait_aliases();
    for i in 0..N {
        let want = if i == 5 { 100 } else { 100 + (N + i) as u64 };
        // SAFETY: as above.
        assert_eq!(unsafe { first(2 * N + i).read() }, want, "page {i}");
    }
    // Half the run again, over the cut pieces: joined into one view.
    assert!(defer_aliases(&[(at(2 * N) as u64, a as u64, (N / 2 * PAGE) as u64)]));
    wait_aliases();
    for i in 0..N / 2 {
        // SAFETY: as above.
        assert_eq!(unsafe { first(2 * N + i).read() }, 100 + i as u64);
    }
    assert!(!runs_on || physical().views.get(&(a + 2 * N * PAGE)).map(|v| v.0) == Some(N / 2 * PAGE));
    // A write through the copy shows at the source.
    // SAFETY: as above.
    unsafe {
        first(2 * N + 1).write(55);
        assert_eq!(first(1).read(), 55);
    }
    // All unmapped.
    assert!(defer_aliases(&[(at(2 * N) as u64, 0, (N * PAGE) as u64)]));
    wait_aliases();
    assert!((2 * N..3 * N).all(|k| query(at(k)).host.State == MEM_RESERVE));
    assert_eq!(views_in(2 * N, 3 * N), 0);
    assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), 2 * N, std::ptr::null()), 1);
    assert_eq!(XMemFreePhysicalPages(2 * N, pages.as_ptr()), 1);
}

/// While the copier makes its system calls with the page lock let go,
/// the title's own maps and copies of other pages go on beside it, a copy
/// from a page the copier is changing sees what the copier left, and
/// every page ends up showing what was asked last.
#[test]
fn copies_and_maps_beside_a_group_in_flight_stay_in_order() {
    let _alone = copier_tests();
    const N: usize = 64;
    let pages = allocate(3 * N);
    let a = XMemVirtualAlloc(std::ptr::null_mut(), 5 * N * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
    let at = |k: usize| (a + k * PAGE) as *mut c_void;
    let first = |k: usize| at(k).cast::<u64>();
    // Pool 0..N shows pages 0..N; pool N..2N pages N..2N.
    let pool: Vec<*mut c_void> = (0..2 * N).map(at).collect();
    assert_eq!(XMemMapPhysicalPagesScatter(pool.as_ptr(), 2 * N, pages.as_ptr()), 1);
    for k in 0..2 * N {
        // SAFETY: mapped read-write.
        unsafe { first(k).write(1000 + k as u64) };
    }
    // 2N..3N shows pool 0..N to begin with: a copy from there finds
    // pages whichever copy into it is done by then.
    let middle: Vec<*mut c_void> = (2 * N..3 * N).map(at).collect();
    assert_eq!(XMemMapPhysicalPagesScatter(middle.as_ptr(), N, pages.as_ptr()), 1);
    let rounds = 20;
    std::thread::scope(|s| {
        // The title's own maps of the third pool, beside the copies.
        let other = s.spawn(|| {
            let to: Vec<*mut c_void> = (4 * N..5 * N).map(at).collect();
            for round in 0..rounds {
                let from = if round % 2 == 0 { &pages[2 * N..3 * N] } else { &pages[..N] };
                assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), N, from.as_ptr()), 1);
            }
        });
        for round in 0..rounds {
            // Copies into 2N..3N, alternately from both pools, and from
            // there (pages the copier may be changing) into 3N..4N.
            let from = if round % 2 == 0 { a } else { a + N * PAGE };
            assert!(defer_aliases(&[(at(2 * N) as u64, from as u64, (N * PAGE) as u64)]));
            assert!(defer_aliases(&[(at(3 * N) as u64, at(2 * N) as u64, (N * PAGE) as u64)]));
        }
        other.join().unwrap();
    });
    wait_aliases();
    assert!(physical().in_flight.is_empty());
    // The last round copied pool N..2N into 2N..3N, then 2N..3N on.
    for k in 0..N {
        // SAFETY: mapped by the copies.
        unsafe {
            assert_eq!(first(2 * N + k).read(), 1000 + (N + k) as u64, "copy {k}");
            // (Its source is looked up when it is asked for, maybe
            // before the copy before it is done: either pool's page.)
            let copied = first(3 * N + k).read();
            assert!(copied == 1000 + k as u64 || copied == 1000 + (N + k) as u64, "copy of the copy {k}: {copied}");
            // The last of the title's maps: pages 0..N.
            assert_eq!(first(4 * N + k).read(), 1000 + k as u64, "map {k}");
        }
    }
    assert!(defer_aliases(&[(at(2 * N) as u64, 0, (2 * N * PAGE) as u64)]));
    wait_aliases();
    assert_eq!(XMemMapPhysicalPagesScatter(pool.as_ptr(), 2 * N, std::ptr::null()), 1);
    let third: Vec<*mut c_void> = (4 * N..5 * N).map(at).collect();
    assert_eq!(XMemMapPhysicalPagesScatter(third.as_ptr(), N, std::ptr::null()), 1);
    assert_eq!(XMemFreePhysicalPages(3 * N, pages.as_ptr()), 1);
}

/// The copier folds into a copy those behind it that change its pages,
/// never past a copy left in the queue that changes one of theirs; a
/// copy a status entry waits for goes first unless an earlier copy
/// changes one of its pages; a fold maps each page as the last copy asks.
#[test]
fn copies_are_picked_and_folded_in_page_order() {
    let _alone = copier_tests();
    let job = |number: u64, pages: &[usize]| Job { number, ops: pages.iter().map(|&p| Op::new(p * PAGE, None)).collect() };
    let numbers = |jobs: &[Job]| jobs.iter().map(|j| j.number).collect::<Vec<_>>();
    let base = 1_000_000u64;
    // A {1,2}, B {3}, C {2,4}, D {4,5}, E {3,5}: C and D fold into A; E
    // changes B's page 3 (left in the queue) and a folded page: it stops.
    let mut queue: std::collections::VecDeque<Job> =
        [job(base, &[1, 2]), job(base + 1, &[3]), job(base + 2, &[2, 4]), job(base + 3, &[4, 5]), job(base + 4, &[3, 5])].into();
    let picked = pick(&mut queue);
    if fold_on() {
        assert_eq!(numbers(&picked), [base, base + 2, base + 3]);
        assert_eq!(numbers(queue.make_contiguous()), [base + 1, base + 4]);
        let (done, ops) = folded(picked);
        assert_eq!(done, [base, base + 2, base + 3]);
        assert_eq!(ops.iter().map(|op| op.at / PAGE).collect::<Vec<_>>(), [1, 2, 4, 5]);
    }
    if precise() {
        // A status entry waits for G, whose page no earlier copy changes.
        let mut queue: std::collections::VecDeque<Job> = [job(base + 10, &[1]), job(base + 11, &[2]), job(base + 12, &[3])].into();
        order().needed.insert(base + 12);
        assert_eq!(numbers(&pick(&mut queue)), [base + 12]);
        assert_eq!(numbers(queue.make_contiguous()), [base + 10, base + 11]);
        // One whose page an earlier copy changes waits its turn.
        let mut queue: std::collections::VecDeque<Job> = [job(base + 20, &[7]), job(base + 21, &[7, 8])].into();
        order().needed.insert(base + 21);
        assert_eq!(picked_first(&mut queue), base + 20);
        order().needed.retain(|&n| n < base);
    }
}

/// A title map waits only for copies not done yet that change one of its
/// pages, and goes on as soon as they are done.
#[test]
fn a_map_waits_only_for_copies_of_its_pages() {
    let _alone = copier_tests();
    // A copy not done yet of a page far from any real one.
    let page = 0x7ff0_0000_0000usize;
    order().targets.insert(page, 1);
    let started = std::time::Instant::now();
    wait_aliases_over(page + PAGE, 4 * PAGE);
    assert!(started.elapsed() < std::time::Duration::from_millis(500), "other pages go on at once");
    let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let waiter = {
        let done = done.clone();
        std::thread::spawn(move || {
            wait_aliases_over(page, PAGE);
            done.load(Ordering::Acquire)
        })
    };
    std::thread::sleep(std::time::Duration::from_millis(30));
    done.store(true, Ordering::Release);
    order().targets.remove(&page);
    ALIASES_MOVED.1.notify_all();
    assert!(waiter.join().unwrap(), "it waited until the copy was done");
}

fn picked_first(queue: &mut std::collections::VecDeque<Job>) -> u64 {
    pick(queue)[0].number
}

/// A status entry enqueued by a thread that asks copies waits for the
/// copies it asked since its last entry, out of order if they are done
/// so; one of a thread that never asked waits for every copy before it.
#[test]
fn a_status_entry_waits_for_the_copies_of_its_own_thread() {
    let _alone = copier_tests();
    let me = this_thread();
    // Copies far past any real one, as `defer_aliases` notes them.
    let (n1, n2) = (2_000_001u64, 2_000_002u64);
    {
        let mut order = order();
        order.pending.insert(n1, me + 1);
        order.pending.insert(n2, me);
        order.askers.insert(me);
        order.last_entry.insert(me, 2_000_000);
    }
    let need = needs_of(&mut order(), me, n2);
    // A second status with no copy asked in between waits for nothing
    // (the range would start after it ends: it panicked, and aborted the
    // process from a title thread).
    let again = needs_of(&mut order(), me, n2);
    if precise() {
        assert_eq!(again, Some(Vec::new()), "nothing new since the last status");
    }
    if precise() {
        assert_eq!(need, Some(vec![n2]), "only this thread's copy");
        assert!(!status_ready(n2, need.as_deref()));
        {
            let mut order = order();
            order.done_above.insert(n2);
            order.pending.remove(&n2);
        }
        assert!(status_ready(n2, need.as_deref()), "done out of order");
    }
    let mut order = order();
    order.pending.remove(&n1);
    order.done_above.retain(|&n| n < 2_000_000);
    order.last_entry.remove(&me);
    order.askers.remove(&me);
    drop(order);
    // A thread that never asked: every copy before it.
    let other = std::thread::spawn(status_needs).join().unwrap();
    assert_eq!(other, None);
}

/// Many pages in one call: mapped, moved over each other's addresses,
/// given twice in one list, copied by the GPU's mappings and unmapped.
#[test]
fn a_scatter_of_many_pages_is_what_one_after_the_other_is() {
    const N: usize = 200;
    let pages = allocate(N);
    let a = XMemVirtualAlloc(std::ptr::null_mut(), 2 * N * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
    let at = |k: usize| (a + k * PAGE) as *mut c_void;
    let first = |k: usize| at(k).cast::<u64>();
    for round in 0..4_usize {
        // Every address shows another page each round.
        let to: Vec<*mut c_void> = (0..N).map(|i| at((i + 7 * round) % N)).collect();
        assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), N, pages.as_ptr()), 1);
        for i in 0..N {
            // SAFETY: mapped read-write.
            unsafe {
                if round > 0 {
                    assert_eq!(first((i + 7 * round) % N).read(), (1000 * (round - 1) + i) as u64);
                }
                first((i + 7 * round) % N).write((1000 * round + i) as u64);
            }
        }
    }
    // The GPU's copies of the mappings, in ranges and one by one; a page
    // mapped from one the same call has mapped shows the same.
    let half = (N / 2 * PAGE) as u64;
    let (from, to) = (a as u64, at(N) as u64);
    assert!(map_aliases(&[(to, from, half), (to + half, to, half)]));
    for k in 0..N / 2 {
        // SAFETY: mapped read-write.
        unsafe {
            assert_eq!(first(N + k).read(), first(k).read());
            assert_eq!(first(N + N / 2 + k).read(), first(k).read());
            first(N + k).write(5);
            assert_eq!(first(k).read(), 5);
        }
    }
    // An address twice: the last one counts; page 0 unmaps.
    let to = [at(0), at(1), at(0), at(2), at(3), at(0)];
    let what = [pages[5], pages[6], 0, 0, pages[7], pages[8]];
    assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), 6, what.as_ptr()), 1);
    soft::settled();
    assert_eq!(query(at(2)).host.State, MEM_RESERVE);
    // SAFETY: mapped read-write; the same page at both.
    unsafe {
        first(0).write(77);
        assert_eq!(XMemMapPhysicalPagesScatter([at(2), at(4), at(6)].as_ptr(), 3, [pages[8]; 3].as_ptr()), 1);
        assert_eq!((first(2).read(), first(4).read(), first(6).read()), (77, 77, 77));
    }
    // A page the title does not own.
    assert_eq!(XMemMapPhysicalPagesScatter([at(0), at(1)].as_ptr(), 2, [pages[0], 1].as_ptr()), 0);
    // All gone, also parts of a larger view.
    assert_eq!(XMemMapPhysicalPages(at(0), 4, std::ptr::null()), at(0));
    // SAFETY: placeholders of ours, nothing mapped in them.
    unsafe { VirtualFree(at(0), 4 * PAGE, MEM_RELEASE | 1 /* MEM_COALESCE_PLACEHOLDERS */) };
    assert_eq!(XMemMapPhysicalPages(at(0), 4, pages.as_ptr()), at(0));
    assert!(map_aliases(&[(a as u64, 0, (2 * N * PAGE) as u64)]));
    assert!((0..2 * N).all(|k| query(at(k)).host.State == MEM_RESERVE));
    assert!(physical().views.range(a..a + 2 * N * PAGE).next().is_none());
    assert_eq!(XMemFreePhysicalPages(N, pages.as_ptr()), 1);
}

/// Pages keep what they hold however often they are mapped, moved and
/// unmapped without a commit or a split of their own.
#[test]
fn pages_mapped_again_hold_what_they_held() {
    let pages = allocate(3);
    let a = XMemVirtualAlloc(std::ptr::null_mut(), 8 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
    assert!(!a.is_null());
    let at = |k: usize| a.wrapping_byte_add(k * PAGE);
    for round in 0..6_usize {
        for (k, page) in pages.iter().enumerate() {
            let to = at((round + 2 * k) % 8);
            assert_eq!(XMemMapPhysicalPages(to, 1, page), to);
            let first = to.cast::<u64>();
            // SAFETY: mapped read-write; the far end of the page too.
            unsafe {
                if round > 0 {
                    assert_eq!(first.read(), (round * 16 + k - 16) as u64);
                    assert_eq!(first.add(PAGE / 8 - 1).read(), k as u64);
                }
                first.write((round * 16 + k) as u64);
                first.add(PAGE / 8 - 1).write(k as u64);
            }
        }
        for k in 0..pages.len() {
            let to = at((round + 2 * k) % 8);
            assert_eq!(XMemMapPhysicalPages(to, 1, std::ptr::null()), to);
            assert_eq!(query(to).host.State, MEM_RESERVE);
        }
        // The title joins what it unmapped: the next view splits it anew.
        if round == 3 {
            // SAFETY: placeholders of ours, nothing mapped in them.
            unsafe {
                VirtualFree(a, 8 * PAGE, MEM_RELEASE | 1 /* MEM_COALESCE_PLACEHOLDERS */)
            };
        }
    }
    assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
}

#[test]
fn mapping_no_pages_changes_nothing() {
    let pages = allocate(2);
    let a = XMemVirtualAlloc(
        std::ptr::null_mut(),
        2 * PAGE,
        MEM_RESERVE | PAGES_64K,
        0,
        PAGE_READWRITE,
    );
    assert!(!a.is_null());
    assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
    // SAFETY: both pages are mapped read-write.
    unsafe { a.cast::<u8>().write(5) };
    let second = a.wrapping_byte_add(PAGE);

    // A count of 0 at the start of a view, inside it and past it: with
    // pages, without (an unmap), and as the GPU's page-mapping copy.
    for at in [a, second, a.wrapping_byte_add(2 * PAGE)] {
        assert_eq!(XMemMapPhysicalPages(at, 0, pages.as_ptr()), at);
        assert_eq!(XMemMapPhysicalPages(at, 0, std::ptr::null()), at);
        assert!(map_alias(at as u64, a as u64, 0));
        assert!(map_alias(at as u64, 0, 0));
    }

    // The view is still the one view it was.
    let view = physical().views.get(&(a as usize)).map(|v| v.0);
    assert_eq!(view, Some(2 * PAGE));
    assert_eq!(query(a).host.State, MEM_COMMIT);
    assert_eq!(query(second).host.State, MEM_COMMIT);
    // SAFETY: still mapped.
    assert_eq!(unsafe { a.cast::<u8>().read() }, 5);

    // A count of 1 still unmaps that page alone.
    assert_eq!(XMemMapPhysicalPages(second, 1, std::ptr::null()), second);
    assert_eq!(query(second).host.State, MEM_RESERVE);
    assert_eq!(query(a).host.State, MEM_COMMIT);
    assert_eq!(XMemMapPhysicalPages(a, 1, std::ptr::null()), a);
    assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
}

/// What a title that maps and unmaps pages all the time costs the
/// workers that write others: 24 threads look pages up, fill one and
/// tell of it, as a request does, while one maps.
/// `cargo test --release -p victory-hle --lib map_bench -- --ignored --nocapture`
#[test]
#[ignore = "a benchmark"]
fn map_bench() {
    use std::sync::atomic::AtomicU64;
    use std::time::{Duration, Instant};
    let pages = allocate(1024);
    let a = XMemVirtualAlloc(std::ptr::null_mut(), 1024 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
    for mapping in [false, true] {
        let (done, waited, worst, maps) =
            (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
        let until = Instant::now() + Duration::from_secs(3);
        std::thread::scope(|s| {
            if mapping {
                s.spawn(|| {
                    let at: Vec<*mut c_void> = (0..256).map(|i| (a + i * PAGE) as *mut c_void).collect();
                    while Instant::now() < until {
                        assert_eq!(XMemMapPhysicalPagesScatter(at.as_ptr(), 256, pages.as_ptr()), 1);
                        assert_eq!(XMemMapPhysicalPagesScatter(at.as_ptr(), 256, std::ptr::null()), 1);
                        maps.fetch_add(512, Ordering::Relaxed);
                    }
                });
            }
            for t in 0..24 {
                let (pages, done, waited, worst) = (&pages, &done, &waited, &worst);
                s.spawn(move || {
                    let mut i = 256 + t * 16;
                    while Instant::now() < until {
                        let page = &pages[i..=i];
                        i = if i == 256 + t * 16 + 15 { 256 + t * 16 } else { i + 1 };
                        let began = Instant::now();
                        assert!(pages_known(page, 0, PAGE));
                        let mut window = page_window(page, 0, PAGE).unwrap();
                        let looked = began.elapsed();
                        window.bytes().fill(t as u8);
                        let began = Instant::now();
                        pages_written(page, 0, PAGE);
                        let took = (looked + began.elapsed()).as_nanos() as u64;
                        waited.fetch_add(took, Ordering::Relaxed);
                        worst.fetch_max(took, Ordering::Relaxed);
                        done.fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
        });
        let n = done.load(Ordering::Relaxed).max(1);
        println!(
            "mapping {mapping}: {:.0} requests/s, {:.1} us of each on lookups and notices (worst {:.1} ms); {:.0} maps/s",
            n as f64 / 3.0,
            waited.load(Ordering::Relaxed) as f64 / n as f64 / 1e3,
            worst.load(Ordering::Relaxed) as f64 / 1e6,
            maps.load(Ordering::Relaxed) as f64 / 3.0
        );
    }
    assert_eq!(XMemFreePhysicalPages(1024, pages.as_ptr()), 1);
}

/// The tests that count on the copier's queue (all it was asked done
/// by `wait_aliases`) run one at a time.
fn copier_tests() -> std::sync::MutexGuard<'static, ()> {
    static ALONE: Mutex<()> = Mutex::new(());
    ALONE.lock().unwrap_or_else(|e| e.into_inner())
}

/// `n` pages of one new allocation.
fn allocate(n: usize) -> Vec<usize> {
    let (mut pages, mut given) = (vec![0; n], n);
    assert_eq!(
        XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
        1
    );
    assert_eq!(given, n);
    pages
}

#[test]
fn a_large_allocation_is_cut_into_sections_and_a_small_one_is_not() {
    assert_eq!(section_lengths(5, false, 2), vec![2, 2, 1]);
    assert_eq!(section_lengths(4, false, 2), vec![2, 2]);
    assert_eq!(section_lengths(2, false, 2), vec![2]);
    assert_eq!(section_lengths(1, false, 2), vec![1]);
    // One heap, or asked to stay whole.
    assert_eq!(section_lengths(5, true, 2), vec![5]);
    assert_eq!(section_lengths(5, false, 0), vec![5]);
    // The 32-bit heap's 185 MB stay in one section.
    let pages = allocate(185 * MIB / PAGE);
    let sections: std::collections::HashSet<usize> =
        pages.iter().map(|p| Arc::as_ptr(&page_table().pages[p].section) as usize).collect();
    assert_eq!(sections.len(), 1);
    assert_eq!(XMemFreePhysicalPages(pages.len(), pages.as_ptr()), 1);
}

/// The host walks all views of a section under its lock, so no section of
/// a large pool may have them all. What the title sees stays the same.
#[test]
fn pages_of_a_large_pool_lie_in_many_sections_and_map_across_them() {
    let _alone = copier_tests();
    let most = section_pages_most();
    let n = ONE_SECTION + most + 3;
    let pages = allocate(n);
    assert!(pages.windows(2).all(|w| w[1] == w[0] + FRAMES), "numbers follow on as before");
    let mut held: HashMap<usize, usize> = HashMap::new();
    for page in &pages {
        let slice = page_table().pages.get(page).cloned().expect("known page");
        assert!(slice.index < slice.section.pages);
        *held.entry(Arc::as_ptr(&slice.section) as usize).or_default() += 1;
    }
    assert!(held.values().all(|&pages| pages <= most), "{:?}", held.values().max());
    assert_eq!(held.values().sum::<usize>(), n);

    // Four pages, two on each side of a cut, at two places.
    let across = &pages[most - 2..most + 2];
    let reserve =
        || XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
    let (a, b) = (reserve(), reserve());
    assert!(!a.is_null() && !b.is_null());
    assert_eq!(XMemMapPhysicalPages(a, 4, across.as_ptr()), a);
    assert!(map_aliases(&[(b as u64, a as u64, 4 * PAGE as u64)]));
    for (k, &page) in across.iter().enumerate() {
        let value = 0x100 + k as u64;
        // SAFETY: mapped read-write at both.
        unsafe {
            a.wrapping_byte_add(k * PAGE).cast::<u64>().write(value);
            assert_eq!(b.wrapping_byte_add(k * PAGE).cast::<u64>().read(), value);
        }
        assert_eq!(page_bytes(page)[..8], value.to_le_bytes());
    }
    assert_eq!(
        runs(across, 0, 4 * PAGE).map(|r| r.iter().map(|&(_, n)| n).collect::<Vec<_>>()),
        Some(vec![2, 2])
    );
    for at in [a, b] {
        assert_eq!(XMemMapPhysicalPages(at, 4, std::ptr::null()), at);
    }
    assert_eq!(XMemFreePhysicalPages(n, pages.as_ptr()), 1);
    assert!(!page_table().pages.contains_key(&pages[0]) && !page_table().pages.contains_key(&pages[n - 1]));
}

/// The bytes of one page, through a view of our own.
fn page_bytes(page: usize) -> Vec<u8> {
    let slice = page_table().pages.get(&page).cloned().expect("known page");
    View::map(&slice, 1).expect("mapped").bytes().to_vec()
}

#[test]
fn runs_group_consecutive_pages_of_one_allocation() {
    let (a, b) = (allocate(3), allocate(1));
    let lengths = |pages: &[usize], offset, len| {
        runs(pages, offset, len).map(|r| r.iter().map(|&(_, n)| n).collect::<Vec<_>>())
    };
    assert_eq!(lengths(&a, 0, 3 * PAGE), Some(vec![3]));
    // Only the pages the bytes reach.
    assert_eq!(lengths(&a, PAGE + 5, 10), Some(vec![1]));
    assert_eq!(lengths(&a, PAGE - 1, 2), Some(vec![2]));
    assert_eq!(lengths(&a, 0, 0), Some(vec![]));
    // Out of order, or across allocations: one run each.
    assert_eq!(
        lengths(&[a[0], a[2], a[1]], 0, 3 * PAGE),
        Some(vec![1, 1, 1])
    );
    assert_eq!(lengths(&[a[1], a[2], b[0]], 0, 3 * PAGE), Some(vec![2, 1]));
    // A slice that follows on in another section starts a run.
    assert_eq!(lengths(&[b[0], a[1]], 0, 2 * PAGE), Some(vec![1, 1]));
    // Too few pages for the bytes, or an unknown one.
    assert_eq!(lengths(&a, 0, 3 * PAGE + 1), None);
    assert_eq!(lengths(&[a[0], 0x10], 0, 2 * PAGE), None);
    assert_eq!(lengths(&a, usize::MAX, 2), None);
    assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
    assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
}

#[test]
fn writes_cross_runs_and_allocations() {
    let (a, b) = (allocate(2), allocate(1));
    let pages = [a[0], a[1], b[0]];
    let data: Vec<u8> = (0..2 * PAGE + 64).map(|i| (i * 7 % 251) as u8).collect();
    let offset = PAGE - 32;
    // Past the third page: the second run is too short.
    assert!(!write_physical(&pages, offset, &data));
    assert!(write_physical(&pages, offset, &data[..2 * PAGE]));
    let seen: Vec<u8> = pages.iter().flat_map(|&p| page_bytes(p)).collect();
    assert!(seen[..offset].iter().all(|&b| b == 0), "before the offset");
    assert_eq!(seen[offset..offset + 2 * PAGE], data[..2 * PAGE]);
    assert!(seen[offset + 2 * PAGE..].iter().all(|&b| b == 0), "after");
    assert!(
        !write_physical(&[a[0], 0x10], 0, &data[..PAGE + 1]),
        "unknown page"
    );
    assert_eq!(XMemFreePhysicalPages(2, a.as_ptr()), 1);
    assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
}

/// Pages say where the title has them mapped, byte for byte (after
/// fork PR #571's test; its runs are whole pages).
#[test]
fn pages_say_where_they_are_mapped() {
    let pages = allocate(3);
    let reserve = |n: usize| {
        let at = XMemVirtualAlloc(std::ptr::null_mut(), n * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!at.is_null());
        at
    };
    // `b` keeps a page unmapped at either end, so that no run at `b`
    // ever touches one at `a`, wherever the host puts the two.
    let (a, b) = (reserve(3), reserve(4));
    assert!(shown_at(&pages, 0, 3 * PAGE).is_empty(), "mapped nowhere");
    // All three at `a`; the last two at `b`, from its second page on.
    assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
    let second = b.wrapping_byte_add(PAGE);
    assert_eq!(XMemMapPhysicalPages(second, 2, pages[1..].as_ptr()), second);
    let (a, second) = (a as usize, second as usize);
    let sorted = |mut runs: Vec<(usize, usize)>| {
        runs.sort_unstable();
        runs
    };
    assert_eq!(shown_at(&pages, 0, PAGE), vec![(a, PAGE)]);
    // A request for part of a page names those bytes alone.
    assert_eq!(shown_at(&pages, 0x4000, 0x3000), vec![(a + 0x4000, 0x3000)]);
    // Across two pages, shown at two addresses each: one run at each.
    assert_eq!(
        shown_at(&pages, PAGE + 1, PAGE),
        sorted(vec![(a + PAGE + 1, PAGE), (second + 1, PAGE)])
    );
    // A page unmapped in the middle of a view: the rest still shows.
    let middle = (a + PAGE) as *mut c_void;
    assert_eq!(XMemMapPhysicalPages(middle, 1, std::ptr::null()), middle);
    assert_eq!(
        shown_at(&pages, 0, 3 * PAGE),
        sorted(vec![(a, PAGE), (a + 2 * PAGE, PAGE), (second, 2 * PAGE)])
    );
    // Too few pages for the bytes: nothing (the write fails too).
    assert!(shown_at(&pages, 0, 3 * PAGE + 1).is_empty());
    for (at, n) in [(a, 3), (second, 2)] {
        let at = at as *mut c_void;
        assert_eq!(XMemMapPhysicalPages(at, n, std::ptr::null()), at);
    }
    assert!(shown_at(&pages, 0, 3 * PAGE).is_empty());
    assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
}

#[test]
fn page_windows_cover_one_run_in_place() {
    let (a, b) = (allocate(3), allocate(1));
    let mut window = page_window(&a, PAGE + 3, PAGE).expect("one run");
    assert_eq!(window.bytes().len(), PAGE);
    window.bytes().fill(0x5a);
    drop(window);
    let (second, third) = (page_bytes(a[1]), page_bytes(a[2]));
    assert!(second[..3].iter().all(|&b| b == 0));
    assert!(second[3..].iter().all(|&b| b == 0x5a));
    assert!(third[..3].iter().all(|&b| b == 0x5a));
    assert!(third[3..].iter().all(|&b| b == 0));
    // Several runs, or an unknown page: no window.
    assert!(page_window(&[a[0], b[0]], 0, PAGE + 1).is_none());
    assert!(page_window(&[a[1], a[0]], 0, PAGE + 1).is_none());
    assert!(page_window(&[0x10], 0, 1).is_none());
    // One page of several is still one run.
    assert!(page_window(&[a[0], b[0]], 0, PAGE).is_some());
    assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
    assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
}

#[test]
fn watched_default_blocks_alloc_below_40bit_and_free() {
    let at = alloc_watched(2 * PAGE, PAGE);
    assert!(!at.is_null());
    assert_eq!(at as usize % PAGE, 0);
    assert!((at as usize) < (1usize << 40));
    // SAFETY: `alloc_watched` committed `2 * PAGE` readable/writable bytes.
    unsafe {
        std::ptr::write_bytes(at.cast::<u8>(), 0xAB, 2 * PAGE);
        assert_eq!(*at.cast::<u8>(), 0xAB);
    }
    assert!(free_watched(at));
    assert!(!free_watched(at));
    // Unaligned addresses bypass the lock and return false.
    assert!(!free_watched((at as usize + 16) as *mut c_void));
}
