//! AMD's shader intrinsics on the host device (`VICTORY_BVH_HW=1`): the
//! driver's `AmdExtD3DCreateInterface` (in `amdxc64.dll`, loaded with the
//! device) gives the shader-intrinsics interface, and the intrinsics are
//! enabled before any root signature or pipeline is made. Their UAV stays at
//! AMD's own place (`u0` in `AMD_EXT_SPACE`, root UAV
//! [`victory_shader::emit::SLOT_AMD_EXT`]).
//! Translations then test ray-tracing nodes of the BVH arena pool with the
//! card's own instruction (`IntersectBvhNode`, `emit/intersect.rs`).

use std::ffi::c_void;

use windows::Win32::Graphics::Direct3D12::ID3D12Device;
use windows::core::{GUID, HRESULT, Interface};

const IID_FACTORY: GUID = GUID::from_u128(0x014937EC_9288_446F_A9AC_D75A8E3A984F);
const IID_INTRINSICS1: GUID = GUID::from_u128(0xE6144584_03DE_439C_9C0B_43AE6D009BC6);
const SUPPORT_INTERSECT_BVH_NODE: u32 = 0x19;

type CreateInterface = unsafe extern "C" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT;

#[repr(C)]
struct FactoryVtbl {
    query_interface: usize,
    add_ref: usize,
    release: usize,
    create_interface: unsafe extern "system" fn(*mut c_void, *mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
}

#[repr(C)]
struct IntrinsicsVtbl {
    query_interface: usize,
    add_ref: usize,
    release: usize,
    get_info: usize,
    check_support: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT,
    enable: unsafe extern "system" fn(*mut c_void) -> HRESULT,
    set_extension_uav_binding: unsafe extern "system" fn(*mut c_void, u32, u32) -> HRESULT,
}

/// Enables the card's node test when `VICTORY_BVH_HW=1` asks and the driver
/// has it; says which in the log.
pub(crate) fn enable(device: &ID3D12Device) {
    if !victory_shader::emit::bvh_hardware_asked() {
        return;
    }
    // SAFETY: a live device; the driver's interfaces as its headers lay them out.
    match unsafe { try_enable(device) } {
        Ok(()) => {
            victory_shader::emit::set_bvh_hardware_ready(true);
            tracing::info!("VICTORY_BVH_HW: ray-tracing nodes in the arena pool use the card's IntersectBvhNode");
        }
        Err(why) => tracing::warn!("VICTORY_BVH_HW: the card's node test is not used: {why}"),
    }
}

unsafe fn try_enable(device: &ID3D12Device) -> Result<(), String> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
    let name: Vec<u16> = "amdxc64.dll\0".encode_utf16().collect();
    // SAFETY: a NUL-terminated name.
    let module = unsafe { GetModuleHandleW(name.as_ptr()) };
    if module.is_null() {
        return Err("amdxc64.dll is not loaded".into());
    }
    // SAFETY: a loaded module and a NUL-terminated name.
    let proc = unsafe { GetProcAddress(module, c"AmdExtD3DCreateInterface".as_ptr().cast()) }
        .ok_or("the driver has no AmdExtD3DCreateInterface")?;
    // SAFETY: the export's signature in AmdExtD3D.h.
    let create: CreateInterface = unsafe { std::mem::transmute(proc) };
    let raw = device.as_raw();
    let mut factory: *mut c_void = std::ptr::null_mut();
    // SAFETY: a live device; out pointer to a local.
    let hr = unsafe { create(raw, &IID_FACTORY, &mut factory) };
    if hr.is_err() || factory.is_null() {
        return Err(format!("no extension factory ({hr:?})"));
    }
    // SAFETY: a COM object whose first field is its table.
    let fv = unsafe { &**(factory as *mut *const FactoryVtbl) };
    let mut intrinsics: *mut c_void = std::ptr::null_mut();
    // SAFETY: as above.
    let hr = unsafe { (fv.create_interface)(factory, raw, &IID_INTRINSICS1, &mut intrinsics) };
    if hr.is_err() || intrinsics.is_null() {
        return Err(format!("no shader-intrinsics interface ({hr:?})"));
    }
    // SAFETY: as above.
    let iv = unsafe { &**(intrinsics as *mut *const IntrinsicsVtbl) };
    // SAFETY: the interface's own methods.
    unsafe {
        let hr = (iv.check_support)(intrinsics, SUPPORT_INTERSECT_BVH_NODE);
        if hr.is_err() {
            return Err(format!("IntersectBvhNode unsupported ({hr:?})"));
        }
        let hr = (iv.enable)(intrinsics);
        if hr.is_err() {
            return Err(format!("Enable refused ({hr:?})"));
        }
    }
    Ok(())
}
