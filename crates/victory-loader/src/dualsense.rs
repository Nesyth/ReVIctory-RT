//! Sony pad output (`VICTORY_DUALSENSE=1` or `VICTORY_DUALSHOCK=1`): the PS5
//! build's light bar colours and, on a DualSense, adaptive trigger effects,
//! written straight to the controller.
//!
//! The controller is found through Windows' HID API (SetupAPI and `HidD_*`),
//! opened shared, and output reports are written to it with `WriteFile` (USB
//! report 0x02 for a DualSense, 0x05 for a DualShock 4, or Bluetooth reports
//! 0x31/0x11 with their CRC), sized to the output report length the device
//! declares. Only the light bar and trigger fields are flagged as valid in our
//! reports, so rumble keeps coming through the usual path (XInput, or the HID
//! pad reader in `gameinput`). A DualShock 4 has no adaptive triggers or
//! actuator haptics; only its light bar is used.
//!
//! Ported from VIctory xmem (lobomfz/VIctory-xmem), where the same reports go
//! to Linux's `/dev/hidrawN` through Wine's `Z:` drive.
//!
//! The trigger effect encodings are the controller's own (as documented by
//! Nielk1's TriggerEffectGenerator); the effects themselves are the ones the
//! PS5 build passes to `scePadSetTriggerEffect`.

use std::sync::{Condvar, Mutex};

/// A trigger effect, as the title describes it (the PS5 build's modes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trigger {
    Off,
    /// Resistance from `position` (0-9) on, `strength` 1-8.
    Feedback {
        position: u8,
        strength: u8,
    },
    /// Resistance between `start` (2-7) and `end` (start+1..=8) that gives way.
    Weapon {
        start: u8,
        end: u8,
        strength: u8,
    },
    /// Vibration from `position` (0-9) on.
    Vibration {
        position: u8,
        amplitude: u8,
        frequency: u8,
    },
    /// Resistance per zone, 0-8 each.
    MultiFeedback([u8; 10]),
    /// Vibration per zone, amplitude 0-8 each, at `frequency` Hz.
    MultiVibration {
        frequency: u8,
        amplitudes: [u8; 10],
    },
    /// Resistance rising (or falling) from `start` to `end`.
    Slope {
        start: u8,
        end: u8,
        start_strength: u8,
        end_strength: u8,
    },
}

/// The controller's 11 bytes for `effect`.
pub fn encode(effect: Trigger) -> [u8; 11] {
    let mut out = [0u8; 11];
    let zones = |out: &mut [u8; 11], mode: u8, strengths: &[u8; 10]| {
        let (mut active, mut force) = (0u16, 0u32);
        for (i, &s) in strengths.iter().enumerate() {
            if s > 0 {
                active |= 1 << i;
                force |= u32::from((s.min(8) - 1) & 7) << (3 * i);
            }
        }
        if active == 0 {
            out[0] = 0x05;
            return;
        }
        out[0] = mode;
        out[1..3].copy_from_slice(&active.to_le_bytes());
        out[3..7].copy_from_slice(&force.to_le_bytes());
    };
    match effect {
        Trigger::Off => out[0] = 0x05,
        Trigger::Feedback { position, strength } => {
            let mut s = [0u8; 10];
            for z in s.iter_mut().skip(usize::from(position.min(9))) {
                *z = strength;
            }
            zones(&mut out, 0x21, &s);
        }
        Trigger::Weapon {
            start,
            end,
            strength,
        } => {
            let (start, end) = (start.clamp(2, 7), end.clamp(start.clamp(2, 7) + 1, 8));
            if strength == 0 {
                out[0] = 0x05;
            } else {
                let mask: u16 = (1 << start) | (1 << end);
                out[0] = 0x25;
                out[1..3].copy_from_slice(&mask.to_le_bytes());
                out[3] = (strength.min(8) - 1) & 7;
            }
        }
        Trigger::Vibration {
            position,
            amplitude,
            frequency,
        } => {
            let mut s = [0u8; 10];
            for z in s.iter_mut().skip(usize::from(position.min(9))) {
                *z = amplitude;
            }
            if frequency == 0 {
                out[0] = 0x05;
            } else {
                zones(&mut out, 0x26, &s);
                if out[0] == 0x26 {
                    out[9] = frequency;
                }
            }
        }
        Trigger::MultiFeedback(s) => zones(&mut out, 0x21, &s),
        Trigger::MultiVibration {
            frequency,
            amplitudes,
        } => {
            if frequency == 0 {
                out[0] = 0x05;
            } else {
                zones(&mut out, 0x26, &amplitudes);
                if out[0] == 0x26 {
                    out[9] = frequency;
                }
            }
        }
        Trigger::Slope {
            start,
            end,
            start_strength,
            end_strength,
        } => {
            let (start, end) = (start.min(8), end.clamp(start.min(8) + 1, 9));
            let slope =
                (f32::from(end_strength) - f32::from(start_strength)) / f32::from(end - start);
            let mut s = [0u8; 10];
            for (i, z) in s.iter_mut().enumerate() {
                let i = i as u8;
                if i >= start {
                    *z = if i <= end {
                        (f32::from(start_strength) + slope * f32::from(i - start)).round() as u8
                    } else {
                        end_strength
                    };
                }
            }
            zones(&mut out, 0x21, &s);
        }
    }
    out
}

/// What the controller should show; `None` where the title has not said.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Output {
    /// Left (L2) and right (R2).
    pub triggers: [Option<Trigger>; 2],
    pub light_bar: Option<[u8; 3]>,
}

/// The light bar's colour after a reset: the system's player one blue.
pub const LIGHT_BAR_DEFAULT: [u8; 3] = [0, 0, 64];

/// The common part of an output report (after the report id, and for
/// Bluetooth after its two tag bytes): 47 bytes.
fn common(out: &Output) -> [u8; 47] {
    let mut c = [0u8; 47];
    if let Some(r) = out.triggers[1] {
        c[0] |= 0x04;
        c[10..21].copy_from_slice(&encode(r));
    }
    if let Some(l) = out.triggers[0] {
        c[0] |= 0x08;
        c[21..32].copy_from_slice(&encode(l));
    }
    if let Some([r, g, b]) = out.light_bar {
        c[1] |= 0x04;
        c[44] = r;
        c[45] = g;
        c[46] = b;
    }
    c
}

/// The common part that takes the light bar from the pad's firmware: lightbar
/// setup enabled (valid_flag2 bit 1) and "light out" (fade the firmware's
/// light). Until it is sent the firmware keeps its own light and ignores our
/// colours; Linux's `hid-playstation` sends it when the pad connects, Windows
/// sends nothing.
fn light_bar_release() -> [u8; 47] {
    let mut c = [0u8; 47];
    c[38] = 0x02;
    c[41] = 0x02;
    c
}

fn usb_from(common: &[u8; 47]) -> [u8; 63] {
    let mut r = [0u8; 63];
    r[0] = 0x02;
    r[1..48].copy_from_slice(common);
    r
}

fn bluetooth_from(common: &[u8; 47], seq: u8) -> [u8; 78] {
    let mut r = [0u8; 78];
    r[0] = 0x31;
    r[1] = (seq & 0x0f) << 4;
    r[2] = 0x10;
    r[3..50].copy_from_slice(common);
    let crc = crc32(&[&[0xa2], &r[..74]]);
    r[74..].copy_from_slice(&crc.to_le_bytes());
    r
}

/// USB output report 0x02 (63 bytes).
pub fn usb_report(out: &Output) -> [u8; 63] {
    usb_from(&common(out))
}

/// Bluetooth output report 0x31 (78 bytes) with sequence number `seq` (0-15).
pub fn bluetooth_report(out: &Output, seq: u8) -> [u8; 78] {
    bluetooth_from(&common(out), seq)
}

/// The DualSense report that releases its light bar to us
/// ([`light_bar_release`]), for `d`, at the length it declares.
pub fn light_bar_release_report(d: &Device, seq: u8) -> Vec<u8> {
    let c = light_bar_release();
    if d.bluetooth {
        fit(&bluetooth_from(&c, seq), d.output_length, true)
    } else {
        fit(&usb_from(&c), d.output_length, false)
    }
}

/// DualShock 4 USB output report 0x05 (32 bytes): the light bar only.
pub fn dualshock4_usb_report(out: &Output) -> [u8; 32] {
    let mut r = [0u8; 32];
    r[0] = 0x05;
    if let Some([red, green, blue]) = out.light_bar {
        r[1] = 0x02; // valid_flag0: light bar
        r[6] = red;
        r[7] = green;
        r[8] = blue;
    }
    r
}

/// DualShock 4 Bluetooth output report 0x11 (78 bytes): the light bar only,
/// with the report's CRC.
pub fn dualshock4_bluetooth_report(out: &Output) -> [u8; 78] {
    let mut r = [0u8; 78];
    r[0] = 0x11;
    r[1] = 0xc0; // hw_control: HID data and CRC
    if let Some([red, green, blue]) = out.light_bar {
        r[3] = 0x02; // valid_flag0: light bar
        r[8] = red;
        r[9] = green;
        r[10] = blue;
    }
    let crc = crc32(&[&[0xa2], &r[..74]]);
    r[74..].copy_from_slice(&crc.to_le_bytes());
    r
}

/// CRC-32 (IEEE, as zlib) over the concatenation of `parts`.
fn crc32(parts: &[&[u8]]) -> u32 {
    let mut crc = !0u32;
    for part in parts {
        for &b in *part {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xedb8_8320
                } else {
                    crc >> 1
                };
            }
        }
    }
    !crc
}

/// A Sony pad that takes our output reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    DualSense,
    DualShock4,
}

/// Which Sony pad a HID device's vendor and product ids name, if any.
pub fn kind_of(vendor: u16, product: u16) -> Option<Kind> {
    match (vendor, product) {
        // DualSense and DualSense Edge.
        (0x054c, 0x0ce6 | 0x0df2) => Some(Kind::DualSense),
        // Both DualShock 4 revisions, and the wireless adapter.
        (0x054c, 0x05c4 | 0x09cc | 0x0ba0) => Some(Kind::DualShock4),
        _ => None,
    }
}

/// Whether a HID interface is reached over Bluetooth: the Bluetooth HID
/// service's id in its path, or input reports longer than the USB ones.
pub fn is_bluetooth(path: &str, input_report_length: u16) -> bool {
    path.to_ascii_lowercase()
        .contains("00001124-0000-1000-8000-00805f9b34fb")
        || input_report_length > 64
}

/// `report` at `length`, the output report length the device declares
/// (Windows takes writes of exactly that length). A USB report is padded
/// with zeros or cut to it (every field we set sits in the first 48 bytes
/// of a DualSense's, 32 of a DualShock 4's); a Bluetooth report is only
/// padded, keeping its CRC where the pad reads it.
pub fn fit(report: &[u8], length: usize, bluetooth: bool) -> Vec<u8> {
    let mut r = report.to_vec();
    if length > r.len() || (!bluetooth && length > 0) {
        r.resize(length, 0);
    }
    r
}

#[derive(Debug, Clone)]
pub struct Device {
    /// The HID interface's device path, for the log.
    pub path: String,
    pub kind: Kind,
    pub bluetooth: bool,
    /// The output report length the device declares.
    pub output_length: usize,
}

#[cfg(windows)]
mod host {
    use windows_sys::Win32::Devices::DeviceAndDriverInstallation::{
        DIGCF_DEVICEINTERFACE, DIGCF_PRESENT, SP_DEVICE_INTERFACE_DATA,
        SP_DEVICE_INTERFACE_DETAIL_DATA_W, SetupDiDestroyDeviceInfoList,
        SetupDiEnumDeviceInterfaces, SetupDiGetClassDevsW, SetupDiGetDeviceInterfaceDetailW,
    };
    use windows_sys::Win32::Devices::HumanInterfaceDevice::{
        HIDD_ATTRIBUTES, HIDP_CAPS, HIDP_STATUS_SUCCESS, HidD_FreePreparsedData,
        HidD_GetAttributes, HidD_GetHidGuid, HidD_GetPreparsedData, HidP_GetCaps,
        PHIDP_PREPARSED_DATA,
    };
    use windows_sys::Win32::Foundation::{
        CloseHandle, GENERIC_READ, GENERIC_WRITE, HANDLE, INVALID_HANDLE_VALUE,
    };
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING, WriteFile,
    };
    use windows_sys::core::GUID;

    use super::{Device, Kind, is_bluetooth, kind_of};

    /// An open HID handle, closed when dropped.
    pub(super) struct Handle(HANDLE);

    // SAFETY: a file handle may be used from any thread; only the output
    // thread writes through this one.
    unsafe impl Send for Handle {}

    impl Drop for Handle {
        fn drop(&mut self) {
            // SAFETY: our own handle, closed once.
            unsafe { CloseHandle(self.0) };
        }
    }

    impl Handle {
        /// Opens the NUL-terminated `path` for reading and writing, shared,
        /// so the input reader (`gameinput`'s HID pads) keeps its own handles.
        fn open(path: &[u16]) -> Option<Handle> {
            // SAFETY: a NUL-terminated path.
            let h = unsafe {
                CreateFileW(
                    path.as_ptr(),
                    GENERIC_READ | GENERIC_WRITE,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    std::ptr::null(),
                    OPEN_EXISTING,
                    0,
                    std::ptr::null_mut(),
                )
            };
            (h != INVALID_HANDLE_VALUE).then_some(Handle(h))
        }

        /// Writes one whole output report.
        pub(super) fn write(&mut self, report: &[u8]) -> std::io::Result<()> {
            let mut written = 0;
            // SAFETY: the report outlives the call; a synchronous handle.
            let ok = unsafe {
                WriteFile(
                    self.0,
                    report.as_ptr(),
                    report.len() as u32,
                    &mut written,
                    std::ptr::null_mut(),
                )
            } != 0;
            if !ok {
                return Err(std::io::Error::last_os_error());
            }
            if written as usize != report.len() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WriteZero,
                    "short HID output report write",
                ));
            }
            Ok(())
        }
    }

    /// The device's ids and its input and output report lengths.
    fn describe(handle: &Handle) -> Option<(u16, u16, u16, u16)> {
        let mut attributes = HIDD_ATTRIBUTES {
            Size: size_of::<HIDD_ATTRIBUTES>() as u32,
            ..Default::default()
        };
        let mut preparsed: PHIDP_PREPARSED_DATA = 0;
        // SAFETY: a valid handle and out pointers; the preparsed data is
        // freed below.
        unsafe {
            if !HidD_GetAttributes(handle.0, &mut attributes) {
                return None;
            }
            kind_of(attributes.VendorID, attributes.ProductID)?;
            if !HidD_GetPreparsedData(handle.0, &mut preparsed) {
                return None;
            }
            let mut caps = HIDP_CAPS::default();
            let status = HidP_GetCaps(preparsed, &mut caps);
            HidD_FreePreparsedData(preparsed);
            (status == HIDP_STATUS_SUCCESS && caps.OutputReportByteLength > 0).then_some((
                attributes.VendorID,
                attributes.ProductID,
                caps.InputReportByteLength,
                caps.OutputReportByteLength,
            ))
        }
    }

    /// The first DualSense or DualShock 4 connected, opened for output.
    pub(super) fn open_first() -> Option<(Device, Handle)> {
        let mut found: Vec<(Device, Handle)> = hid_paths()
            .into_iter()
            .filter(|path| {
                String::from_utf16_lossy(path)
                    .to_ascii_lowercase()
                    .contains("054c")
            })
            .filter_map(|path| {
                let handle = Handle::open(&path)?;
                let (vendor, product, input, output) = describe(&handle)?;
                let name = String::from_utf16_lossy(&path[..path.len() - 1]);
                let device = Device {
                    bluetooth: is_bluetooth(&name, input),
                    kind: kind_of(vendor, product)?,
                    path: name,
                    output_length: usize::from(output),
                };
                Some((device, handle))
            })
            .collect();
        // A DualSense first, then by path, so the choice is stable.
        found.sort_by(|a, b| {
            (a.0.kind != Kind::DualSense, &a.0.path).cmp(&(b.0.kind != Kind::DualSense, &b.0.path))
        });
        found.into_iter().next()
    }

    /// The device paths of every present HID interface, NUL-terminated.
    fn hid_paths() -> Vec<Vec<u16>> {
        let mut guid = GUID::from_u128(0);
        let mut paths = Vec::new();
        // SAFETY: SetupAPI enumeration with buffers we own; the list is
        // destroyed at the end.
        unsafe {
            HidD_GetHidGuid(&mut guid);
            let set = SetupDiGetClassDevsW(
                &guid,
                std::ptr::null(),
                std::ptr::null_mut(),
                DIGCF_PRESENT | DIGCF_DEVICEINTERFACE,
            );
            if set == INVALID_HANDLE_VALUE as isize {
                return paths;
            }
            for index in 0.. {
                let mut interface = SP_DEVICE_INTERFACE_DATA {
                    cbSize: size_of::<SP_DEVICE_INTERFACE_DATA>() as u32,
                    ..Default::default()
                };
                if SetupDiEnumDeviceInterfaces(set, std::ptr::null(), &guid, index, &mut interface)
                    == 0
                {
                    break;
                }
                let mut size = 0;
                SetupDiGetDeviceInterfaceDetailW(
                    set,
                    &interface,
                    std::ptr::null_mut(),
                    0,
                    &mut size,
                    std::ptr::null_mut(),
                );
                if size == 0 {
                    continue;
                }
                // A u32-aligned buffer: cbSize, then the path.
                let mut buffer = vec![0u32; (size as usize).div_ceil(4)];
                let detail = buffer
                    .as_mut_ptr()
                    .cast::<SP_DEVICE_INTERFACE_DETAIL_DATA_W>();
                (*detail).cbSize = size_of::<SP_DEVICE_INTERFACE_DETAIL_DATA_W>() as u32;
                if SetupDiGetDeviceInterfaceDetailW(
                    set,
                    &interface,
                    detail,
                    size,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ) == 0
                {
                    continue;
                }
                let start = std::ptr::addr_of!((*detail).DevicePath).cast::<u16>();
                let chars = (size as usize - 4) / 2;
                let path = std::slice::from_raw_parts(start, chars);
                let end = path.iter().position(|&c| c == 0).unwrap_or(path.len());
                paths.push(path[..end].iter().copied().chain([0]).collect());
            }
            SetupDiDestroyDeviceInfoList(set);
        }
        paths
    }
}

/// The latest output asked for, and whether it was written yet.
static WANTED: Mutex<(Output, bool)> = Mutex::new((
    Output {
        triggers: [None, None],
        light_bar: None,
    },
    true,
));
static CHANGED: Condvar = Condvar::new();

/// Asks for `out` to be shown; written by the output thread when it changed.
pub fn show(out: Output) {
    let mut wanted = WANTED.lock().unwrap_or_else(|e| e.into_inner());
    if wanted.0 != out {
        *wanted = (out, false);
        CHANGED.notify_one();
    }
}

/// How long to wait for an output change before looking for the controller
/// again while none is open.
#[cfg(windows)]
const RETRY: std::time::Duration = std::time::Duration::from_secs(2);

/// Opens the first Sony pad, if one is connected.
#[cfg(windows)]
fn open() -> Option<(Device, host::Handle)> {
    let (d, handle) = host::open_first()?;
    tracing::info!(
        path = %d.path,
        kind = ?d.kind,
        bluetooth = d.bluetooth,
        output_length = d.output_length,
        "Sony pad: writing light bar and trigger effects to it"
    );
    Some((d, handle))
}

/// The output report for `d`, at the length it declares.
pub fn report_for(d: &Device, out: &Output, seq: u8) -> Vec<u8> {
    let report = match (d.kind, d.bluetooth) {
        (Kind::DualSense, true) => bluetooth_report(out, seq).to_vec(),
        (Kind::DualSense, false) => usb_report(out).to_vec(),
        (Kind::DualShock4, true) => dualshock4_bluetooth_report(out).to_vec(),
        (Kind::DualShock4, false) => dualshock4_usb_report(out).to_vec(),
    };
    fit(&report, d.output_length, d.bluetooth)
}

/// Starts the thread that writes the controller's output reports. It finds
/// the controller at start, and again when it is plugged in later or a write
/// fails.
#[cfg(windows)]
pub fn start() {
    const NONE: &str = "Sony pad: no DualSense or DualShock 4 found over HID; light bar and trigger effects are not shown";
    let spawned = std::thread::Builder::new()
        .name("victory-sony-pad".into())
        .spawn(|| {
            let mut device = open();
            let mut seq = 0u8;
            // Whether the open DualSense's light bar was released to us.
            let mut released = false;
            let mut announced = device.is_none();
            if announced {
                tracing::warn!("{NONE}");
            }
            loop {
                let out = {
                    let mut wanted = WANTED.lock().unwrap_or_else(|e| e.into_inner());
                    while wanted.1 {
                        if device.is_none() {
                            let (next, timeout) = CHANGED
                                .wait_timeout(wanted, RETRY)
                                .unwrap_or_else(|e| e.into_inner());
                            wanted = next;
                            if timeout.timed_out() {
                                break;
                            }
                        } else {
                            wanted = CHANGED.wait(wanted).unwrap_or_else(|e| e.into_inner());
                        }
                    }
                    wanted.1 = true;
                    wanted.0
                };
                if device.is_none() {
                    device = open();
                    if device.is_none() && !announced {
                        tracing::warn!("{NONE}");
                        announced = true;
                    }
                }
                if let Some((d, handle)) = device.as_mut() {
                    let mut next_seq = || {
                        if d.bluetooth {
                            seq = (seq + 1) & 0x0f;
                        }
                        seq
                    };
                    // A DualSense's light bar is taken from its firmware once
                    // per connection, before the first colour.
                    let mut written = Ok(());
                    let mut out = out;
                    if d.kind == Kind::DualSense {
                        if !released {
                            written = handle.write(&light_bar_release_report(d, next_seq()));
                            if written.is_ok() {
                                released = true;
                                tracing::info!(
                                    "Sony pad: light bar released from the pad's firmware"
                                );
                            }
                        }
                        // Released, the firmware's light is out: the default
                        // colour until the title names one.
                        out.light_bar.get_or_insert(LIGHT_BAR_DEFAULT);
                    }
                    if written.is_ok() {
                        written = handle.write(&report_for(d, &out, next_seq()));
                    }
                    if let Err(e) = written {
                        tracing::warn!(error = %e, "Sony pad: write failed; looking for it again");
                        device = None;
                        released = false;
                        // Retry with this output once it is found again.
                        WANTED.lock().unwrap_or_else(|e| e.into_inner()).1 = false;
                        std::thread::sleep(std::time::Duration::from_secs(2));
                    }
                }
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "Sony pad: the output thread did not start");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trigger_encodings() {
        assert_eq!(encode(Trigger::Off), [5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        // Weapon from 2 to 6 at full strength: the bytes tested on a pad.
        assert_eq!(
            encode(Trigger::Weapon {
                start: 2,
                end: 6,
                strength: 8
            }),
            [0x25, 0x44, 0x00, 0x07, 0, 0, 0, 0, 0, 0, 0]
        );
        // Vibration from zone 4, amplitude 8, 30 Hz: zones 4-9, 7 in each.
        let v = encode(Trigger::Vibration {
            position: 4,
            amplitude: 8,
            frequency: 30,
        });
        let force: u32 = (4..10).map(|z| 7u32 << (3 * z)).sum();
        assert_eq!(v[..3], [0x26, 0xf0, 0x03]);
        assert_eq!(u32::from_le_bytes(v[3..7].try_into().unwrap()), force);
        assert_eq!(v[9], 30);
        // Feedback from zone 5 at strength 3.
        let f = encode(Trigger::Feedback {
            position: 5,
            strength: 3,
        });
        assert_eq!(f[0], 0x21);
        assert_eq!(u16::from_le_bytes([f[1], f[2]]), 0b11_1110_0000);
        assert_eq!(
            u32::from_le_bytes(f[3..7].try_into().unwrap()),
            (5..10).map(|z| 2u32 << (3 * z)).sum()
        );
        // Per zone, as the title's multi-position effects send it.
        let m = encode(Trigger::MultiFeedback([0, 0, 0, 0, 0, 0, 2, 3, 2, 2]));
        assert_eq!(u16::from_le_bytes([m[1], m[2]]), 0b11_1100_0000);
        assert_eq!(encode(Trigger::MultiFeedback([0; 10]))[0], 0x05);
        // Vibration per zone: zones 7 and 8 at amplitudes 2 and 8, 40 Hz.
        let mv = encode(Trigger::MultiVibration {
            frequency: 40,
            amplitudes: [0, 0, 0, 0, 0, 0, 0, 2, 8, 0],
        });
        assert_eq!(mv[..3], [0x26, 0x80, 0x01]);
        assert_eq!(
            u32::from_le_bytes(mv[3..7].try_into().unwrap()),
            (1 << 21) | (7 << 24)
        );
        assert_eq!(mv[9], 40);
        assert_eq!(
            encode(Trigger::MultiVibration {
                frequency: 0,
                amplitudes: [8; 10]
            })[0],
            0x05
        );
        // A slope from 1 to 8 over zones 0-7.
        let s = encode(Trigger::Slope {
            start: 0,
            end: 7,
            start_strength: 1,
            end_strength: 8,
        });
        assert_eq!(u16::from_le_bytes([s[1], s[2]]), 0x3ff);
        assert_eq!(s[3] & 7, 0);
    }

    #[test]
    fn reports() {
        let out = Output {
            triggers: [
                None,
                Some(Trigger::Weapon {
                    start: 2,
                    end: 6,
                    strength: 8,
                }),
            ],
            light_bar: Some([255, 0, 255]),
        };
        let usb = usb_report(&out);
        assert_eq!((usb[0], usb[1], usb[2]), (0x02, 0x04, 0x04));
        assert_eq!(usb[11..15], [0x25, 0x44, 0x00, 0x07]);
        assert_eq!(usb[45..48], [255, 0, 255]);
        let bt = bluetooth_report(&out, 3);
        assert_eq!(bt[..5], [0x31, 0x30, 0x10, 0x04, 0x04]);
        assert_eq!(bt[3..50], usb[1..48]);
        assert_eq!(crc32(&[b"123456789"]), 0xcbf4_3926);
        let crc = u32::from_le_bytes(bt[74..].try_into().unwrap());
        assert_eq!(crc, crc32(&[&[0xa2], &bt[..74]]));
    }

    #[test]
    fn devices() {
        assert_eq!(kind_of(0x054c, 0x0ce6), Some(Kind::DualSense));
        assert_eq!(kind_of(0x054c, 0x0df2), Some(Kind::DualSense));
        assert_eq!(kind_of(0x054c, 0x05c4), Some(Kind::DualShock4));
        assert_eq!(kind_of(0x054c, 0x09cc), Some(Kind::DualShock4));
        assert_eq!(kind_of(0x046d, 0xc08b), None);
        // A Bluetooth DualSense as Windows names it, and a USB one.
        assert!(is_bluetooth(
            r"\\?\HID#{00001124-0000-1000-8000-00805F9B34FB}_VID&0002054C_PID&0CE6#9&1&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}",
            78
        ));
        assert!(!is_bluetooth(
            r"\\?\hid#vid_054c&pid_0ce6&mi_03#8&1&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}",
            64
        ));
    }

    #[test]
    fn a_bluetooth_dualshock_4_report_keeps_its_crc_when_padded() {
        let d = Device {
            path: String::new(),
            kind: Kind::DualShock4,
            bluetooth: true,
            output_length: 547,
        };
        let out = Output {
            triggers: [None, None],
            light_bar: Some([10, 20, 30]),
        };
        let r = report_for(&d, &out, 0);
        assert_eq!(r.len(), 547);
        assert_eq!(r[..78], dualshock4_bluetooth_report(&out));
        assert!(r[78..].iter().all(|&b| b == 0));
    }

    #[test]
    fn the_light_bar_release_is_what_linux_sends() {
        let bt = Device {
            path: String::new(),
            kind: Kind::DualSense,
            bluetooth: true,
            output_length: 547,
        };
        let r = light_bar_release_report(&bt, 2);
        assert_eq!(r.len(), 547);
        assert_eq!(r[..3], [0x31, 0x20, 0x10]);
        // valid_flag2 lightbar setup, and "light out", in the common part.
        assert_eq!((r[3 + 38], r[3 + 41]), (0x02, 0x02));
        // Nothing else asked for: no motor, trigger or light bar flags.
        assert_eq!((r[3], r[4]), (0, 0));
        let crc = crc32(&[&[0xa2], &r[..74]]);
        assert_eq!(r[74..78], crc.to_le_bytes());
        let usb = light_bar_release_report(
            &Device {
                bluetooth: false,
                output_length: 48,
                ..bt
            },
            0,
        );
        assert_eq!(usb.len(), 48);
        assert_eq!((usb[0], usb[1 + 38], usb[1 + 41]), (0x02, 0x02, 0x02));
    }

    #[test]
    fn reports_fit_the_declared_length() {
        let out = Output {
            triggers: [None, Some(Trigger::Off)],
            light_bar: Some([1, 2, 3]),
        };
        let usb = |length| Device {
            path: String::new(),
            kind: Kind::DualSense,
            bluetooth: false,
            output_length: length,
        };
        // Cut to the 48 bytes Windows declares for a USB DualSense, with the
        // light bar still in it; padded when the device declares more.
        let r = report_for(&usb(48), &out, 0);
        assert_eq!(r.len(), 48);
        assert_eq!(r[45..48], [1, 2, 3]);
        assert_eq!(report_for(&usb(64), &out, 0).len(), 64);
        // Bluetooth: padded past the CRC, never cut.
        let bt = Device {
            bluetooth: true,
            output_length: 547,
            ..usb(0)
        };
        let r = report_for(&bt, &out, 5);
        assert_eq!(r.len(), 547);
        assert_eq!(r[..78], bluetooth_report(&out, 5));
        assert!(r[78..].iter().all(|&b| b == 0));
    }

    #[test]
    fn dualshock4_reports() {
        let out = Output {
            triggers: [Some(Trigger::Off), None],
            light_bar: Some([10, 20, 30]),
        };
        let usb = dualshock4_usb_report(&out);
        assert_eq!(usb.len(), 32);
        assert_eq!((usb[0], usb[1]), (0x05, 0x02));
        assert_eq!(usb[6..9], [10, 20, 30]);

        let bt = dualshock4_bluetooth_report(&out);
        assert_eq!(bt.len(), 78);
        assert_eq!((bt[0], bt[1], bt[3]), (0x11, 0xc0, 0x02));
        assert_eq!(bt[8..11], [10, 20, 30]);
        let crc = u32::from_le_bytes(bt[74..].try_into().unwrap());
        assert_eq!(crc, crc32(&[&[0xa2], &bt[..74]]));
    }
}
