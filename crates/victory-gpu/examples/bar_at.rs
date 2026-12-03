//! Probe: can this PC's driver map a heap in card memory the CPU writes
//! (`D3D12_HEAP_TYPE_GPU_UPLOAD`, resizable BAR) at an address of our
//! choosing? xcl's trick: the address is left free (a hole), every other free
//! stretch of 1 GiB or more is reserved for a moment, so the driver's mapping
//! can only land in the hole. Also the CPU's write and read speed there.
//!
//! `cargo run --release -p victory-gpu --example bar_at -- [MB ...]` (sizes,
//! default 64 256 1024); `low` among them tries a hole below 4 GiB too.

#[cfg(windows)]
fn main() {
    use std::ffi::c_void;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
        VirtualQuery,
    };

    unsafe fn groom(hole: usize, len: usize) -> Vec<usize> {
        let (top, mut a, mut got) = (0x7FFF_FFFE_0000usize, 0x1_0000usize, Vec::new());
        while a < top {
            let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            if unsafe { VirtualQuery(a as *const c_void, &mut m, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
                break;
            }
            let (base, end) = (m.BaseAddress as usize, (m.BaseAddress as usize + m.RegionSize).min(top));
            a = end;
            if m.State != MEM_FREE || m.RegionSize < (1 << 30) {
                continue;
            }
            let s = ((base + 0xFFFF) & !0xFFFF).saturating_add(256 << 20);
            for (s, e) in [(s, end.min(hole)), (s.max(hole + len), end)] {
                let mut s = s;
                while s < e {
                    let n = (e - s).min(1 << 40);
                    let p = unsafe { VirtualAlloc(s as *const c_void, n, MEM_RESERVE, PAGE_NOACCESS) };
                    if !p.is_null() {
                        got.push(p as usize);
                    }
                    s += n;
                }
            }
        }
        got
    }

    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let low = args.iter().any(|a| a == "low");
    args.retain(|a| a != "low");
    let sizes: Vec<usize> =
        if args.is_empty() { vec![64, 256, 1024] } else { args.iter().filter_map(|a| a.parse().ok()).collect() };

    let mut device: Option<ID3D12Device> = None;
    unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.expect("device");
    let device = device.expect("device");
    let mut o16 = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
    let ok = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS16, (&raw mut o16).cast(), size_of_val(&o16) as u32)
    };
    println!("GPU_UPLOAD heaps: {:?} ({ok:?})", o16.GPUUploadHeapSupported);

    for &mb in &sizes {
        for want_low in [false, true] {
            if want_low && !low {
                continue;
            }
            let size = mb << 20;
            // The hole: an address the system would give such a stretch, left free.
            let base = unsafe {
                if want_low {
                    // Below 4 GiB, as the title's 32-bit graphics heap is: the first free 64 KiB-aligned stretch.
                    let mut a = 0x1000_0000usize;
                    let mut got = 0usize;
                    while a + size < 0xF000_0000 {
                        let p = VirtualAlloc(a as *const c_void, size, MEM_RESERVE, PAGE_NOACCESS);
                        if !p.is_null() {
                            got = p as usize;
                            break;
                        }
                        a += 0x100_0000;
                    }
                    got
                } else {
                    VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_NOACCESS) as usize
                }
            };
            if base == 0 {
                println!("{mb} MB low={want_low}: no stretch to try");
                continue;
            }
            unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) };
            let t0 = std::time::Instant::now();
            let groomed = unsafe { groom(base, size) };
            let heap_desc = D3D12_HEAP_DESC {
                SizeInBytes: size as u64,
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() },
                Alignment: 0x1_0000,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            };
            let mut heap: Option<ID3D12Heap> = None;
            let made = unsafe { device.CreateHeap(&heap_desc, &mut heap) };
            let mut mapped = 0usize;
            let mut buf: Option<ID3D12Resource> = None;
            if made.is_ok() {
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: size as u64,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                let placed = unsafe {
                    device.CreatePlacedResource(
                        heap.as_ref().unwrap(),
                        0,
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut buf,
                    )
                };
                if placed.is_ok() {
                    let mut p: *mut c_void = std::ptr::null_mut();
                    if unsafe { buf.as_ref().unwrap().Map(0, Some(&D3D12_RANGE::default()), Some(&mut p)) }.is_ok() {
                        mapped = p as usize;
                    }
                } else {
                    println!("  CreatePlacedResource: {placed:?}");
                }
            } else {
                println!("  CreateHeap: {made:?}");
            }
            let reservations = groomed.len();
            for p in groomed {
                unsafe { VirtualFree(p as *mut c_void, 0, MEM_RELEASE) };
            }
            let took = t0.elapsed();
            println!(
                "{mb} MB low={want_low}: hole {base:#x}, mapped at {mapped:#x}: {} ({reservations} reservations, {:.1} ms)",
                if mapped == base { "IN THE HOLE" } else { "elsewhere" },
                took.as_secs_f64() * 1e3
            );
            if mapped != 0 {
                // The CPU's speed there: write the whole of it, then read it.
                let words = size / 8;
                let at = mapped as *mut u64;
                let t = std::time::Instant::now();
                for i in 0..words {
                    unsafe { at.add(i).write_volatile(i as u64) };
                }
                let w = t.elapsed().as_secs_f64();
                let t = std::time::Instant::now();
                let n = (words / 16).max(1);
                let mut sum = 0u64;
                for i in 0..n {
                    sum = sum.wrapping_add(unsafe { at.add(i).read_volatile() });
                }
                let r = t.elapsed().as_secs_f64();
                let good = (0..n).step_by(4096).all(|i| unsafe { at.add(i).read_volatile() } == i as u64);
                println!(
                    "  CPU write {:.2} GB/s, read {:.3} GB/s (first sixteenth), sum {sum:#x}, contents {}",
                    size as f64 / w / 1e9,
                    (n * 8) as f64 / r / 1e9,
                    if good { "right" } else { "WRONG" }
                );
                unsafe { buf.as_ref().unwrap().Unmap(0, None) };
            }
            drop(buf);
            drop(heap);
        }
    }
}

#[cfg(not(windows))]
fn main() {}
