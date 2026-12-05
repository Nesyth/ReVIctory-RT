//! Build script for `victory`:
//! 1. Exports the D3D12 Agility SDK opt-in symbols (`D3D12SDKVersion`,
//!    `D3D12SDKPath`, defined in `src/main.rs`) from `victory.exe` and
//!    delay-loads `d3d12.dll`, so `agility::init()` runs before `d3d12.dll`
//!    loads and picks up a local `D3D12\D3D12Core.dll` on Windows 10 without
//!    breaking Windows 11 hosts where the folder is absent.
//! 2. Compresses the bundled FidelityFX and Streamline DLLs with `zlib-rs`
//!    (level 9) into `OUT_DIR` and generates `bundled_dlls.rs`, shrinking the
//!    standalone single-file executable while verifying integrity via BLAKE3.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

const FIDELITYFX_DIR: &str = "../../bin/fidelityfx-2.4.0";
const FIDELITYFX_FILES: [&str; 4] = [
    "LICENSE.txt",
    "amd_fidelityfx_loader_dx12.dll",
    "amd_fidelityfx_upscaler_dx12.dll",
    "amd_fidelityfx_framegeneration_dx12.dll",
];

const STREAMLINE_DIR: &str = "../../bin/streamline";
const STREAMLINE_FILES: [&str; 8] = [
    "sl.interposer.dll",
    "sl.common.dll",
    "sl.dlss.dll",
    "sl.dlss_g.dll",
    "sl.pcl.dll",
    "sl.reflex.dll",
    "nvngx_dlss.dll",
    "nvngx_dlssg.dll",
];

struct PackedEntry {
    name: &'static str,
    raw_len: usize,
    hash: [u8; 32],
    out_file: String,
}

fn pack_group(manifest_dir: &Path, out_dir: &Path, prefix: &str, rel_dir: &str, files: &[&'static str]) -> Vec<PackedEntry> {
    let mut entries = Vec::with_capacity(files.len());
    for &name in files {
        let rel = format!("{rel_dir}/{name}");
        println!("cargo:rerun-if-changed={rel}");
        let src_path = manifest_dir.join(&rel);
        let raw = std::fs::read(&src_path).unwrap_or_else(|e| panic!("reading {}: {e}", src_path.display()));
        let hash = *blake3::hash(&raw).as_bytes();
        let hex = blake3::Hash::from_bytes(hash).to_hex();

        let safe = format!("{prefix}_{name}.zlib");
        let zpath: PathBuf = out_dir.join(&safe);
        let mpath: PathBuf = out_dir.join(format!("{safe}.meta"));
        let expected_meta = format!("{hex} {}", raw.len());

        let cached_ok = zpath.is_file()
            && std::fs::read_to_string(&mpath).is_ok_and(|m| m.trim() == expected_meta);

        if !cached_ok {
            let mut buf = vec![0u8; zlib_rs::compress_bound(raw.len())];
            let (packed, rc) = zlib_rs::compress_slice(&mut buf, &raw, zlib_rs::DeflateConfig::new(9));
            assert_eq!(rc, zlib_rs::ReturnCode::Ok, "zlib compress failed for {name}");
            std::fs::write(&zpath, packed)
                .unwrap_or_else(|e| panic!("writing {}: {e}", zpath.display()));
            std::fs::write(&mpath, &expected_meta)
                .unwrap_or_else(|e| panic!("writing {}: {e}", mpath.display()));
        }

        entries.push(PackedEntry {
            name,
            raw_len: raw.len(),
            hash,
            out_file: safe,
        });
    }
    entries
}

fn emit_array(out: &mut String, const_name: &str, entries: &[PackedEntry]) {
    let _ = writeln!(out, "const {const_name}: [BundledFile; {}] = [", entries.len());
    for e in entries {
        let _ = writeln!(out, "    BundledFile {{");
        let _ = writeln!(out, "        name: {:?},", e.name);
        let _ = writeln!(out, "        raw_len: {},", e.raw_len);
        let _ = writeln!(out, "        hash: {:?},", e.hash);
        let _ = writeln!(
            out,
            "        compressed: include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{}\")),",
            e.out_file
        );
        let _ = writeln!(out, "    }},");
    }
    let _ = writeln!(out, "];");
}

/// Builds a Win32 `.res` file containing `RT_ICON` (IDs `1..=N`) and
/// `RT_GROUP_ICON` (ID `1`) directly from a multi-size `.ico` file, so MSVC
/// `link.exe` embeds the application icon into `victory.exe` without requiring
/// `rc.exe` on `PATH`.
fn write_icon_res(ico_path: &Path, res_path: &Path) {
    let ico = std::fs::read(ico_path)
        .unwrap_or_else(|e| panic!("reading {}: {e}", ico_path.display()));
    assert!(ico.len() >= 6, "icon file too small: {}", ico_path.display());
    let reserved = u16::from_le_bytes([ico[0], ico[1]]);
    let ico_type = u16::from_le_bytes([ico[2], ico[3]]);
    let count = u16::from_le_bytes([ico[4], ico[5]]) as usize;
    assert!(reserved == 0 && ico_type == 1 && count > 0, "invalid ICO header");
    assert!(ico.len() >= 6 + count * 16, "truncated ICO directory");

    let mut res = Vec::with_capacity(ico.len() + 512);
    // Standard 32-byte empty resource header that starts every 32-bit `.res` file.
    res.extend_from_slice(&0u32.to_le_bytes()); // DataSize = 0
    res.extend_from_slice(&32u32.to_le_bytes()); // HeaderSize = 32
    res.extend_from_slice(&[0xff, 0xff, 0x00, 0x00]); // Type = 0
    res.extend_from_slice(&[0xff, 0xff, 0x00, 0x00]); // Name = 0
    res.extend_from_slice(&[0u8; 16]); // DataVersion, MemoryFlags, LanguageId, Version, Characteristics

    let push_entry = |buf: &mut Vec<u8>, res_type: u16, res_id: u16, data: &[u8]| {
        buf.extend_from_slice(&(data.len() as u32).to_le_bytes());
        buf.extend_from_slice(&32u32.to_le_bytes()); // HeaderSize for numeric Type + Name
        buf.extend_from_slice(&0xffffu16.to_le_bytes());
        buf.extend_from_slice(&res_type.to_le_bytes());
        buf.extend_from_slice(&0xffffu16.to_le_bytes());
        buf.extend_from_slice(&res_id.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // DataVersion
        buf.extend_from_slice(&0x1030u16.to_le_bytes()); // MOVEABLE | PURE | DISCARDABLE
        buf.extend_from_slice(&0x0409u16.to_le_bytes()); // en-US
        buf.extend_from_slice(&0u32.to_le_bytes()); // Version
        buf.extend_from_slice(&0u32.to_le_bytes()); // Characteristics
        buf.extend_from_slice(data);
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
    };

    const RT_ICON: u16 = 3;
    const RT_GROUP_ICON: u16 = 14;

    let mut group = Vec::with_capacity(6 + count * 14);
    group.extend_from_slice(&ico[0..6]); // idReserved, idType, idCount

    for i in 0..count {
        let entry = &ico[6 + i * 16..6 + (i + 1) * 16];
        let size = u32::from_le_bytes([entry[8], entry[9], entry[10], entry[11]]) as usize;
        let offset = u32::from_le_bytes([entry[12], entry[13], entry[14], entry[15]]) as usize;
        assert!(offset + size <= ico.len(), "ICO frame {i} out of bounds");
        let icon_id = (i + 1) as u16;
        push_entry(&mut res, RT_ICON, icon_id, &ico[offset..offset + size]);

        // GRPICONDIRENTRY: first 12 bytes match ICONDIRENTRY, followed by u16 nId.
        group.extend_from_slice(&entry[0..12]);
        group.extend_from_slice(&icon_id.to_le_bytes());
    }

    push_entry(&mut res, RT_GROUP_ICON, 1, &group);
    std::fs::write(res_path, &res)
        .unwrap_or_else(|e| panic!("writing {}: {e}", res_path.display()));
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=assets/icon.ico");
    let windows = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
    let msvc = std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    if windows && msvc {
        let icon_res = out_dir.join("victory_icon.res");
        write_icon_res(&manifest_dir.join("assets/icon.ico"), &icon_res);
        println!("cargo:rustc-link-arg-bin=victory={}", icon_res.display());
        println!("cargo:rustc-link-arg-bin=victory=/EXPORT:D3D12SDKVersion,DATA");
        println!("cargo:rustc-link-arg-bin=victory=/EXPORT:D3D12SDKPath,DATA");
        // Delay-load `d3d12.dll` so `agility::init()` at the top of `main()`
        // runs BEFORE `d3d12.dll` loads and reads `D3D12SDKVersion`.
        println!("cargo:rustc-link-arg-bin=victory=/DELAYLOAD:d3d12.dll");
        println!("cargo:rustc-link-arg-bin=victory=delayimp.lib");
    }

    let ffx = pack_group(&manifest_dir, &out_dir, "ffx", FIDELITYFX_DIR, &FIDELITYFX_FILES);
    let sl = pack_group(&manifest_dir, &out_dir, "sl", STREAMLINE_DIR, &STREAMLINE_FILES);

    let mut code = String::new();
    code.push_str(
        "struct BundledFile {\n    name: &'static str,\n    raw_len: usize,\n    hash: [u8; 32],\n    compressed: &'static [u8],\n}\n\n",
    );
    emit_array(&mut code, "FIDELITYFX", &ffx);
    code.push('\n');
    emit_array(&mut code, "STREAMLINE", &sl);

    let gen_path = out_dir.join("bundled_dlls.rs");
    if std::fs::read_to_string(&gen_path).ok().as_deref() != Some(code.as_str()) {
        std::fs::write(&gen_path, code)
            .unwrap_or_else(|e| panic!("writing {}: {e}", gen_path.display()));
    }
}
