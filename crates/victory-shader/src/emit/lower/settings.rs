//! Host GPU settings, wave size, native FP16, and pixel-mask thread-locals.

use super::*;

/// The widest wave the host GPU runs (0: not known – no host-specific forms); see
/// [`set_host_max_wave`].
pub(super) static HOST_MAX_WAVE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The host GPU's `WaveLaneCountMax`: 32 lets console wave64 compute programs whose cross-lane
/// code stays inside 32-lane halves run in waves of 32 instead of being refused.
pub fn set_host_max_wave(lanes: u32) {
    HOST_MAX_WAVE.store(lanes, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    /// See [`take_needs`].
    pub(super) static NEEDS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    /// See [`with_local_waves`].
    pub(super) static LOCAL_WAVES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_local_waves_any`].
    pub(super) static LOCAL_ANY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// As [`with_local_waves`], with every other use of a lane mask as a number
/// and every lane read and write taken per host wave too: the program runs
/// as it would on a console of 32-lane waves, lanes numbered 0..31 or
/// 32..63 by half. Right for code that only relies on what HLSL's wave
/// operations promise; a program that takes one wave to be its whole
/// thread group gets per-half results. The last resort for programs that
/// do not translate otherwise.
pub(crate) fn with_local_waves_any<R>(f: impl FnOnce() -> R) -> R {
    let was = LOCAL_ANY.replace(true);
    let r = with_local_waves(f);
    LOCAL_ANY.set(was);
    r
}

/// Runs `f` with console wave64 programs on 32-lane hosts lowered with each
/// host wave as a wave of its own ("local"): no exchange between the two
/// halves of a console wave, so no barriers and no need for every lane to
/// reach the code. What HLSL's wave operations promise holds for any
/// division of the threads into waves, and the idiom the title's compute
/// programs use them for does not care which wave a thread is in: count or
/// sum over the wave, the first lane reserves that many slots with an atomic
/// add, every lane takes the base (`WaveReadLaneFirst`) plus its prefix.
/// Each lane still gets a slot of its own; only the order differs.
/// Only that idiom's operations are lowered this way: a lane mask read as
/// a number by anything but a bit count, a first-set-bit or `v_mbcnt`, and
/// lane reads and writes outside whole-wave sections, stop the translation.
/// shortcut: where a count or sum goes is not checked. A program that uses
/// a wave-wide result as data for the whole console wave (a tile's maximum,
/// say, with one wave per thread group) gets its half's result. It is used
/// only for programs that do not translate otherwise.
pub(crate) fn with_local_waves<R>(f: impl FnOnce() -> R) -> R {
    let was = LOCAL_WAVES.replace(true);
    let r = f();
    LOCAL_WAVES.set(was);
    r
}

/// `VICTORY_F16_NEAREST=1`: the results of 16-bit float operations (`v_add_f16`,
/// `v_mul_f16`, `v_cvt_f16_f32` ...) are rounded to nearest as the console rounds them
/// ([`Lower::f16_nearest`]) instead of as the host's `f32tof16` does (toward zero on NVIDIA:
/// the last place of a result that is not exact is then one lower than the console's).
/// Off by default: it is exact but untried in a game run, and adds instructions to every
/// such operation. The wave sum of 16-bit floats ([`Lower::half_sum`]) is always exact.
pub(super) fn f16_nearest_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_F16_NEAREST.get() {
        return on;
    }
    pub(super) static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_F16_NEAREST").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`f16_nearest_on`], for its thread only.
    pub(crate) static TEST_F16_NEAREST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// How `v_mul_legacy_f32` and its kin are written (`VICTORY_LEGACY_MUL`, an
/// experiment; part of the shader cache's key).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LegacyMul {
    /// Unset: 0 times anything is 0, as the console computes it.
    Exact,
    /// `plain`: the host's product (0 times an infinity or no number is no
    /// number). Not right; an upper bound of what the exact forms cost.
    Plain,
    /// `or`: a zero factor tested by two comparisons (the form of hosts that
    /// are not RDNA), each factor's test shared by the products it is in.
    /// Exact.
    Or,
    /// `data`: as `or`, and a factor computed only from what the program
    /// reads (memory, constants, inputs) by sums, products and the like is
    /// taken to be finite (`Module::finite_data`): 0 times an infinity or no
    /// number the program computes (a reciprocal of 0, a logarithm of 0) is
    /// still 0; 0 times one it reads is not.
    Data,
}

pub(super) fn legacy_mul_form() -> LegacyMul {
    #[cfg(test)]
    if let Some(form) = TEST_LEGACY_MUL.get() {
        return form;
    }
    pub(super) static FORM: std::sync::OnceLock<LegacyMul> = std::sync::OnceLock::new();
    *FORM.get_or_init(|| match std::env::var("VICTORY_LEGACY_MUL").as_deref() {
        Ok("plain") => LegacyMul::Plain,
        Ok("or") => LegacyMul::Or,
        Ok("data") => LegacyMul::Data,
        _ => LegacyMul::Exact,
    })
}

/// The form of legacy products for a cache's key: `None` for the exact one
/// (`VICTORY_LEGACY_MUL` unset or unknown), so that its translations keep
/// their key.
pub fn legacy_mul_key() -> Option<&'static str> {
    match legacy_mul_form() {
        LegacyMul::Exact => None,
        LegacyMul::Plain => Some("plain"),
        LegacyMul::Or => Some("or"),
        LegacyMul::Data => Some("data"),
    }
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`legacy_mul_form`], for its thread only.
    pub(crate) static TEST_LEGACY_MUL: std::cell::Cell<Option<LegacyMul>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_F16_MODE=0`: 16-bit float results round as before whatever the
/// console's MODE register says ([`Lower::f16_result`], [`f16_round_modes`]).
/// On by default. Part of the shader cache's key.
pub(super) fn f16_mode_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_F16_MODE.get() {
        return on;
    }
    pub(super) static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_F16_MODE").is_none_or(|v| v != "0"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`f16_mode_on`], for its thread only.
    pub(crate) static TEST_F16_MODE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_CS_DERIVATIVES=1`: a compute program's samples with an implicit
/// level (`image_sample`, `image_sample_b`; 1842 in the title, nearly all
/// in the ray-tracing material resolves and the deferred apply passes) take
/// the gradients the console's hardware forms from each quad of lanes
/// ([`Lower::lane_gradients`]) instead of reading level 0. Off by default:
/// untried in a game run. Part of the shader cache's key.
pub(super) fn cs_derivatives_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_CS_DERIVATIVES.get() {
        return on;
    }
    pub(super) static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CS_DERIVATIVES").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`cs_derivatives_on`], for its thread only.
    pub(crate) static TEST_CS_DERIVATIVES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_WAVE_OWN_BITS=0`: a wave OR where not every lane runs is refused as before
/// ([`super::super::own_bits`]).
pub(super) fn own_bits_on() -> bool {
    pub(super) static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAVE_OWN_BITS").is_none_or(|v| v != "0"))
}

/// What the translator was told of the host, for a cache's key: the widest
/// wave, the view heap's limit, where the raw twins of its views start, and
/// what it writes for the console's own hardware.
pub fn host_settings() -> [u32; 4] {
    [host_max_wave(), super::super::shader::view_heap_limit(), super::super::shader::raw_views(), host_rdna()]
}

pub(super) static HOST_RDNA: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(super) static HOST_NVIDIA: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(super) static HOST_NATIVE_FP16: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
pub(super) static HOST_HW_BVH: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Tells the translator that AMD hardware BVH ray-node intersection
/// (`IAmdExtD3DShaderIntrinsics::IntersectBvhNode`) is active on this device
/// with the given opcode (`0x22`), or `0` when unavailable.
pub fn set_host_hw_bvh(opcode: u8) {
    HOST_HW_BVH.store(opcode, std::sync::atomic::Ordering::Relaxed);
}

/// Whether `VICTORY_HW_BVH` is enabled (on by default on AMD RDNA 2/3/4 GPUs;
/// set `VICTORY_HW_BVH=0` to force software BVH emulation).
pub fn hw_bvh_switch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_HW_BVH")
            .ok()
            .is_none_or(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false"))
    })
}

/// Active AMD hardware BVH intrinsic opcode (`0x22`), or `0` when inactive.
pub fn host_hw_bvh_opcode() -> u8 {
    if hw_bvh_switch() {
        HOST_HW_BVH.load(std::sync::atomic::Ordering::Relaxed)
    } else {
        0
    }
}

/// Whether AMD hardware BVH ray-node intersection is active on this host.
pub fn host_hw_bvh_active() -> bool {
    host_hw_bvh_opcode() != 0
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`host_hw_bvh`], for its thread only (`0` = off).
    pub(crate) static TEST_HW_BVH: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
    /// Override for [`bvh_va_cache_on`] in unit tests.
    pub(crate) static TEST_BVH_VA_CACHE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Hardware BVH opcode active for lowering (`0` = software BVH fallback).
pub(crate) fn host_hw_bvh() -> u8 {
    #[cfg(test)]
    if let Some(op) = TEST_HW_BVH.get() {
        return op;
    }
    host_hw_bvh_opcode()
}

/// Whether hardware BVH lowering uses a per-lane 1-entry 64 KiB page-VA cache
/// (`VICTORY_BVH_VA_CACHE=0` disables; on by default).
pub fn bvh_va_cache_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_BVH_VA_CACHE.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_VA_CACHE").is_none_or(|v| v != "0"))
}

/// Tells the translator that the host's shaders run on AMD RDNA hardware
/// ([`super::super::rdna_float`]).
pub fn set_host_rdna(on: bool) {
    HOST_RDNA.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Tells the translator that the host GPU is an NVIDIA adapter (`0x10de`).
pub fn set_host_nvidia(on: bool) {
    HOST_NVIDIA.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the host GPU was detected as NVIDIA (`0x10de`).
pub fn host_nvidia() -> bool {
    HOST_NVIDIA.load(std::sync::atomic::Ordering::Relaxed)
}

/// Resolves `VICTORY_NVIDIA` (`"1"` = force on, `"0"` = force off, unset /
/// `"auto"` = follow `detected_nvidia`). Pure helper for testing.
pub fn parse_nvidia_mode(env: Option<&str>, detected_nvidia: bool) -> bool {
    match env.map(str::trim) {
        Some("1") | Some("on") | Some("true") => true,
        Some("0") | Some("off") | Some("false") => false,
        _ => detected_nvidia,
    }
}

/// Whether NVIDIA compatibility fixes are active (`VICTORY_NVIDIA=1`, or
/// auto-enabled when an NVIDIA adapter is detected unless `VICTORY_NVIDIA=0`).
pub fn nvidia_mode() -> bool {
    pub(super) static OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let forced = *OVERRIDE.get_or_init(|| {
        std::env::var("VICTORY_NVIDIA").ok().and_then(|v| match v.trim() {
            "1" | "on" | "true" => Some(true),
            "0" | "off" | "false" => Some(false),
            _ => None,
        })
    });
    forced.unwrap_or_else(host_nvidia)
}

/// Tells the translator whether the host device supports SM 6.2 native 16-bit
/// shader ops (`D3D12_FEATURE_D3D12_OPTIONS4::Native16BitShaderOpsSupported`).
pub fn set_host_native_fp16(supported: bool) {
    HOST_NATIVE_FP16.store(supported, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the host device supports native SM 6.2 16-bit shader ops (defaults
/// to `true` when no device was probed yet).
pub fn host_native_fp16() -> bool {
    HOST_NATIVE_FP16.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`host_rdna`], for its thread only.
    pub(crate) static TEST_RDNA: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// The bits of [`super::super::rdna`] that count on this host.
pub(crate) fn host_rdna() -> u32 {
    #[cfg(test)]
    if let Some(bits) = TEST_RDNA.get() {
        return bits;
    }
    if HOST_RDNA.load(std::sync::atomic::Ordering::Relaxed) { super::super::rdna_float() } else { 0 }
}

/// The refusal of a first half of an interpolation whose result is read
/// as data ([`Lower::interp`]).
pub(crate) const FIRST_HALF: &str = "the first half of an interpolation";

thread_local! {
    /// Whether first halves of interpolations are evaluated as the pair
    /// they start ([`with_first_half_pairs`]).
    pub(super) static FIRST_HALF_PAIRS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The form of a pixel program for draws under the console's sample mask ([`with_pixel_mask`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PixelMask {
    /// The row of the input signature the program reads `SV_Position` from when its own
    /// signature has none: the row the stage before it writes the position in
    /// ([`super::super::position_row`]); `None`, after the program's other rows. The host links a pixel
    /// program's position by its row, as any other input: in another row than the vertex or mesh
    /// program's, the pipeline is refused.
    pub position_row: Option<u32>,
}

thread_local! {
    /// The form pixel programs are translated in for draws under the console's sample mask
    /// ([`with_pixel_mask`]); `None`: the plain one.
    pub(super) static PIXEL_MASK: std::cell::Cell<Option<PixelMask>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` (a translation, on this thread) with pixel programs made for draws under the
/// console's sample mask (`OMSetSampleMaskX`): at entry each pixel whose place in its 2x2 quad
/// has its bit clear in the dword the host sets ([`super::super::shader::USER_PIXEL_MASK`]) is
/// discarded, and the program loses D3D12's early depth test (`VICTORY_EARLY_DEPTH`), which
/// would write the depth of the pixels it discards. Other stages are left alone.
///
/// The title fades between an object's levels of detail this way: the old and the new one drawn
/// with complementary masks, a pixel of each quad more every few frames. A host pipeline has no
/// mask that changes per draw and by pixel of the quad (its `SampleMask` is per sample of each
/// pixel alike), so draws under one take a second translation of their pixel program, made only
/// for them, and every other draw keeps the first. The caller keys its cache by the form
/// (`victory-gpu`'s `shader_cache`); the translator reads no switch for it.
///
/// From trustno1-coder/VIctory-NVIDIA 0938dd9 (GPL-3.0-or-later). There a program without
/// `SV_Position` always reads it after its other rows ([`PixelMask::position_row`] `None`); a
/// vertex program that writes the position before its attributes then has no pipeline with it.
pub fn with_pixel_mask<R>(mask: PixelMask, f: impl FnOnce() -> R) -> R {
    /// Puts the thread's choice back, also when `f` panics (a pipeline's build is caught and its
    /// thread goes on to other programs).
    struct Back(Option<PixelMask>);
    impl Drop for Back {
        fn drop(&mut self) {
            PIXEL_MASK.set(self.0);
        }
    }
    let _back = Back(PIXEL_MASK.replace(Some(mask)));
    f()
}

/// Whether this thread translates in the masked form ([`with_pixel_mask`]).
#[cfg(test)]
pub(crate) fn pixel_mask_form() -> bool {
    PIXEL_MASK.get().is_some()
}

/// Runs `translate` with first halves of interpolations evaluated as the
/// pair they start: the translation of a program refused with
/// [`FIRST_HALF`] (`VICTORY_FIRST_HALF=0`: refused again, as before).
pub(crate) fn with_first_half_pairs<R>(translate: impl FnOnce() -> R) -> R {
    let before = FIRST_HALF_PAIRS.replace(true);
    let result = translate();
    FIRST_HALF_PAIRS.set(before);
    result
}

thread_local! {
    /// Whether a mask operation on numbers read as data is the number it
    /// computes ([`with_mask_ops_on_numbers`]).
    pub(super) static MASK_OPS_ON_NUMBERS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `translate` with 32-bit scalar bit operations that structurisation
/// took for lane masks, but whose operands are numbers, read as data as the
/// numbers they compute (`Lower::mask_op_on_numbers`): the translation of a
/// program refused with [`MASK_ELSEWHERE`] and only of such a program, so
/// no program that translated without it changes.
pub(crate) fn with_mask_ops_on_numbers<R>(translate: impl FnOnce() -> R) -> R {
    let before = MASK_OPS_ON_NUMBERS.replace(true);
    let result = translate();
    MASK_OPS_ON_NUMBERS.set(before);
    result
}

pub fn host_max_wave() -> u32 {
    THREAD_MAX_WAVE
        .get()
        .unwrap_or_else(|| HOST_MAX_WAVE.load(std::sync::atomic::Ordering::Relaxed))
}

thread_local! {
    pub(crate) static THREAD_MAX_WAVE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

#[cfg(all(test, windows))]
pub(crate) use self::THREAD_MAX_WAVE as TEST_HOST_WAVE;

/// Override the detected wave width for the current translation worker.
/// `None` follows the host, including an adapter first opened by that worker.
pub fn set_thread_max_wave(lanes: Option<u32>) {
    THREAD_MAX_WAVE.set(lanes);
}

pub(crate) fn reads_mask_as_data(st: &Structured, i: &Inst) -> bool {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let ops: Vec<&Operand> = match &i.fields {
        // A mask operation (its result a mask) is no data use.
        Fields::Sop { .. }
            if i.writes
                .iter()
                .any(|&(r, w)| matches!(r, Reg::S(_)) && is_mask(w)) =>
        {
            return false;
        }
        Fields::Sop { src, .. } => src.iter().collect(),
        Fields::Valu(v)
            if !matches!(i.name(), "v_cndmask_b32") && !i.name().contains("_co_ci_") =>
        {
            v.src.iter().collect()
        }
        _ => return false,
    };
    ops.into_iter().any(|op| match *op {
        Operand::Scalar { code, .. } if code != NULL => i.read(Reg::S(code)).is_some_and(is_mask),
        _ => false,
    })
}

