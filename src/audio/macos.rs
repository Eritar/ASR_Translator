//! macOS capture via Core Audio process taps (macOS 14.4+, Apple silicon).
//!
//! A `CATapDescription` (stereo mixdown of the chosen app's processes, or a
//! global tap for the whole system) becomes a process tap, which is wrapped
//! in a private aggregate device whose IOProc delivers the tapped audio.
//! First use triggers the "System Audio Recording" permission prompt; the app
//! bundle's Info.plist carries `NSAudioCaptureUsageDescription`.

use std::collections::BTreeMap;
use std::ffi::{CStr, c_void};
use std::ptr::{NonNull, null};
use std::sync::atomic::Ordering;
use std::time::Duration;

use anyhow::{Result, anyhow, bail};
use crossbeam_channel::Sender;
use objc2::AnyThread;
use objc2::rc::Retained;
use objc2_core_audio::*;
use objc2_core_audio_types::{AudioBuffer, AudioBufferList, AudioStreamBasicDescription, AudioTimeStamp};
use objc2_core_foundation::{CFDictionary, CFRetained, CFString};
use objc2_foundation::{NSArray, NSDictionary, NSMutableDictionary, NSNumber, NSString, NSUUID};
use parking_lot::Mutex;

use super::{Capture, Sink, SourceInfo, StatusFn};
use crate::config::SourceSel;

const SYSTEM_OBJECT: AudioObjectID = kAudioObjectSystemObject as AudioObjectID;

fn addr(selector: AudioObjectPropertySelector) -> AudioObjectPropertyAddress {
    AudioObjectPropertyAddress {
        mSelector: selector,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain,
    }
}

fn check(status: i32, what: &str) -> Result<()> {
    if status != 0 {
        let b = status.to_be_bytes();
        let fourcc: String = if b.iter().all(|c| c.is_ascii_graphic()) { b.iter().map(|&c| c as char).collect() } else { String::new() };
        bail!("{what} failed: OSStatus {status} {fourcc}");
    }
    Ok(())
}

/// Read a fixed-size property value.
unsafe fn get_prop<T: Copy>(obj: AudioObjectID, selector: AudioObjectPropertySelector, qualifier: Option<&[u8]>) -> Result<T> {
    let mut a = addr(selector);
    let mut out = std::mem::MaybeUninit::<T>::uninit();
    let mut size = std::mem::size_of::<T>() as u32;
    let (qs, qp) = qualifier.map_or((0, null()), |q| (q.len() as u32, q.as_ptr() as *const c_void));
    let st = unsafe {
        AudioObjectGetPropertyData(obj, NonNull::from(&mut a), qs, qp, NonNull::from(&mut size), NonNull::new_unchecked(out.as_mut_ptr() as *mut c_void))
    };
    check(st, "AudioObjectGetPropertyData")?;
    Ok(unsafe { out.assume_init() })
}

unsafe fn get_prop_array<T: Copy + Default>(obj: AudioObjectID, selector: AudioObjectPropertySelector) -> Result<Vec<T>> {
    let mut a = addr(selector);
    let mut size = 0u32;
    check(
        unsafe { AudioObjectGetPropertyDataSize(obj, NonNull::from(&mut a), 0, null(), NonNull::from(&mut size)) },
        "AudioObjectGetPropertyDataSize",
    )?;
    let n = size as usize / std::mem::size_of::<T>();
    let mut v = vec![T::default(); n];
    if n == 0 {
        return Ok(v);
    }
    check(
        unsafe {
            AudioObjectGetPropertyData(obj, NonNull::from(&mut a), 0, null(), NonNull::from(&mut size), NonNull::new_unchecked(v.as_mut_ptr() as *mut c_void))
        },
        "AudioObjectGetPropertyData",
    )?;
    v.truncate(size as usize / std::mem::size_of::<T>());
    Ok(v)
}

unsafe fn get_string(obj: AudioObjectID, selector: AudioObjectPropertySelector) -> Result<String> {
    let p: *const CFString = unsafe { get_prop(obj, selector, None)? };
    let s = NonNull::new(p as *mut CFString).ok_or_else(|| anyhow!("null string"))?;
    let s = unsafe { CFRetained::from_raw(s) };
    Ok(s.to_string())
}

struct Proc {
    object: AudioObjectID,
    pid: i32,
    bundle: String,
    playing: bool,
}

fn processes() -> Result<Vec<Proc>> {
    let objs: Vec<AudioObjectID> = unsafe { get_prop_array(SYSTEM_OBJECT, kAudioHardwarePropertyProcessObjectList)? };
    Ok(objs
        .into_iter()
        .filter_map(|o| unsafe {
            let pid: i32 = get_prop(o, kAudioProcessPropertyPID, None).ok()?;
            let bundle = get_string(o, kAudioProcessPropertyBundleID).unwrap_or_default();
            let playing = get_prop::<u32>(o, kAudioProcessPropertyIsRunningOutput, None).map_or(false, |v| v != 0);
            Some(Proc { object: o, pid, bundle, playing })
        })
        .collect())
}

/// Group key: bundle id without helper suffixes, so a browser's helper
/// processes (which do the actual playback) belong to the browser.
fn app_key(p: &Proc) -> String {
    if p.bundle.is_empty() {
        return format!("pid:{}", p.pid);
    }
    let lower = p.bundle.to_ascii_lowercase();
    match lower.find(".helper") {
        Some(i) => p.bundle[..i].to_string(),
        None => p.bundle.clone(),
    }
}

fn display_name(key: &str, pid: i32) -> String {
    let sys = sysinfo::System::new_with_specifics(
        sysinfo::RefreshKind::nothing().with_processes(sysinfo::ProcessRefreshKind::nothing()),
    )
    .ok();
    if let Some(p) = sys.as_ref().and_then(|s| s.process(sysinfo::Pid::from_u32(pid as u32))) {
        return p.name().to_string_lossy().to_string();
    }
    key.rsplit('.').next().unwrap_or(key).to_string()
}

fn groups() -> Result<BTreeMap<String, Vec<Proc>>> {
    let mut g: BTreeMap<String, Vec<Proc>> = BTreeMap::new();
    for p in processes()? {
        if p.pid == std::process::id() as i32 {
            continue;
        }
        g.entry(app_key(&p)).or_default().push(p);
    }
    Ok(g)
}

pub fn list_apps() -> Result<Vec<SourceInfo>> {
    let mut v: Vec<(bool, SourceInfo)> = groups()?
        .into_iter()
        .map(|(key, procs)| {
            let playing = procs.iter().any(|p| p.playing);
            let root = procs.iter().find(|p| p.bundle == key).unwrap_or(&procs[0]);
            let name = display_name(&key, root.pid);
            let name = if playing { format!("▶ {name}") } else { name };
            (playing, SourceInfo { id: Some(key), name })
        })
        .collect();
    v.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.name.cmp(&b.1.name)));
    Ok(v.into_iter().map(|(_, s)| s).collect())
}

fn ns(s: &CStr) -> Retained<NSString> {
    NSString::from_str(s.to_str().unwrap())
}

/// Everything created for one capture; torn down in reverse on drop.
struct Tap {
    tap: AudioObjectID,
    agg: AudioObjectID,
    proc_id: AudioDeviceIOProcID,
    ctx: *mut IoCtx,
}

struct IoCtx {
    sink: Mutex<Sink>,
    scratch: Mutex<Vec<f32>>,
    alive: std::sync::atomic::AtomicBool,
}

impl Drop for Tap {
    fn drop(&mut self) {
        unsafe {
            if self.proc_id.is_some() {
                AudioDeviceStop(self.agg, self.proc_id);
                AudioDeviceDestroyIOProcID(self.agg, self.proc_id);
            }
            if self.agg != 0 {
                AudioHardwareDestroyAggregateDevice(self.agg);
            }
            if self.tap != 0 {
                AudioHardwareDestroyProcessTap(self.tap);
            }
            if !self.ctx.is_null() {
                drop(Box::from_raw(self.ctx));
            }
        }
    }
}

unsafe extern "C-unwind" fn io_proc(
    _dev: AudioObjectID,
    _now: NonNull<AudioTimeStamp>,
    input: NonNull<AudioBufferList>,
    _in_time: NonNull<AudioTimeStamp>,
    _output: NonNull<AudioBufferList>,
    _out_time: NonNull<AudioTimeStamp>,
    client: *mut c_void,
) -> i32 {
    if client.is_null() {
        return 0;
    }
    // A panic must never unwind into Core Audio's realtime thread: that
    // takes the whole app down. (The panic hook has logged it; this buffer
    // is just dropped.)
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { io_proc_body(input, client) }));
    0
}

unsafe fn io_proc_body(input: NonNull<AudioBufferList>, client: *mut c_void) {
    let ctx = unsafe { &*(client as *const IoCtx) };
    let list = unsafe { input.as_ref() };
    let n = list.mNumberBuffers as usize;
    if n == 0 {
        return;
    }
    let bufs = unsafe { std::slice::from_raw_parts(list.mBuffers.as_ptr(), n) };
    let floats = |b: &AudioBuffer, max: usize| -> &[f32] {
        if b.mData.is_null() || b.mDataByteSize < 4 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(b.mData as *const f32, (b.mDataByteSize as usize / 4).min(max)) }
        }
    };
    let (Some(mut scratch), Some(mut sink)) = (ctx.scratch.try_lock(), ctx.sink.try_lock()) else { return };
    scratch.clear();
    if n == 1 {
        // Interleaved: pass straight through (Sink downmixes).
        scratch.extend_from_slice(floats(&bufs[0], usize::MAX));
    } else {
        // Planar: interleave the channels.
        let frames = bufs[0].mDataByteSize as usize / 4;
        let planes: Vec<&[f32]> = bufs.iter().map(|b| floats(b, frames)).collect();
        for i in 0..frames {
            for p in &planes {
                scratch.push(p.get(i).copied().unwrap_or(0.0));
            }
        }
    }
    if !scratch.is_empty() && !sink.push(&scratch) {
        ctx.alive.store(false, Ordering::Relaxed);
    }
}

fn default_output_uid() -> Result<String> {
    unsafe {
        let dev: AudioObjectID = get_prop(SYSTEM_OBJECT, kAudioHardwarePropertyDefaultSystemOutputDevice, None)?;
        get_string(dev, kAudioDevicePropertyDeviceUID)
    }
}

fn create_tap(objects: Option<&[AudioObjectID]>, tx: &Sender<Vec<f32>>) -> Result<Tap> {
    let mut t = Tap { tap: 0, agg: 0, proc_id: None, ctx: std::ptr::null_mut() };
    unsafe {
        let numbers: Vec<Retained<NSNumber>> =
            objects.unwrap_or(&[]).iter().map(|&o| NSNumber::new_u32(o)).collect();
        let arr = NSArray::from_retained_slice(&numbers);
        let desc = match objects {
            Some(_) => CATapDescription::initStereoMixdownOfProcesses(CATapDescription::alloc(), &arr),
            None => CATapDescription::initStereoGlobalTapButExcludeProcesses(CATapDescription::alloc(), &arr),
        };
        desc.setPrivate(true);
        desc.setMuteBehavior(CATapMuteBehavior::Unmuted);
        desc.setName(&NSString::from_str("livecaption tap"));
        check(AudioHardwareCreateProcessTap(Some(&desc), &mut t.tap), "AudioHardwareCreateProcessTap (permission denied or macOS < 14.4?)")?;
        let tap_uid = desc.UUID().UUIDString();

        let fmt: AudioStreamBasicDescription = get_prop(t.tap, kAudioTapPropertyFormat, None)?;
        let rate = fmt.mSampleRate as u32;
        let channels = fmt.mChannelsPerFrame.max(1) as usize;

        let out_uid = default_output_uid()?;
        let sub_tap = NSMutableDictionary::<NSString, objc2::runtime::AnyObject>::new();
        sub_tap.insert(&*ns(kAudioSubTapUIDKey), &*tap_uid);
        sub_tap.insert(&*ns(kAudioSubTapDriftCompensationKey), &*NSNumber::new_bool(true));
        let sub_dev = NSMutableDictionary::<NSString, objc2::runtime::AnyObject>::new();
        sub_dev.insert(&*ns(kAudioSubDeviceUIDKey), &*NSString::from_str(&out_uid));

        let d = NSMutableDictionary::<NSString, objc2::runtime::AnyObject>::new();
        d.insert(&*ns(kAudioAggregateDeviceNameKey), &*NSString::from_str("livecaption"));
        d.insert(&*ns(kAudioAggregateDeviceUIDKey), &*NSUUID::new().UUIDString());
        d.insert(&*ns(kAudioAggregateDeviceMainSubDeviceKey), &*NSString::from_str(&out_uid));
        d.insert(&*ns(kAudioAggregateDeviceIsPrivateKey), &*NSNumber::new_bool(true));
        d.insert(&*ns(kAudioAggregateDeviceIsStackedKey), &*NSNumber::new_bool(false));
        d.insert(&*ns(kAudioAggregateDeviceTapAutoStartKey), &*NSNumber::new_bool(true));
        d.insert(&*ns(kAudioAggregateDeviceSubDeviceListKey), &*NSArray::from_retained_slice(&[sub_dev]));
        d.insert(&*ns(kAudioAggregateDeviceTapListKey), &*NSArray::from_retained_slice(&[sub_tap]));
        let dict: &NSDictionary<NSString, objc2::runtime::AnyObject> = &d;
        let cf: &CFDictionary = &*(dict as *const _ as *const CFDictionary);
        check(AudioHardwareCreateAggregateDevice(cf, NonNull::from(&mut t.agg)), "AudioHardwareCreateAggregateDevice")?;

        let ctx = Box::new(IoCtx {
            sink: Mutex::new(Sink::new(rate, channels, tx.clone())),
            scratch: Mutex::new(Vec::with_capacity(8192)),
            alive: std::sync::atomic::AtomicBool::new(true),
        });
        t.ctx = Box::into_raw(ctx);
        check(
            AudioDeviceCreateIOProcID(t.agg, Some(io_proc), t.ctx as *mut c_void, NonNull::from(&mut t.proc_id)),
            "AudioDeviceCreateIOProcID",
        )?;
        check(AudioDeviceStart(t.agg, t.proc_id), "AudioDeviceStart")?;
    }
    Ok(t)
}

pub fn start(sel: &SourceSel, tx: Sender<Vec<f32>>, status: StatusFn) -> Result<Capture> {
    let sel = sel.clone();
    Ok(Capture::spawn("coreaudio-tap", move |stop| {
        while !stop.load(Ordering::Relaxed) {
            let objects = match &sel.id {
                None => None,
                Some(key) => match groups().ok().and_then(|mut g| g.remove(key)) {
                    Some(procs) => Some(procs.iter().map(|p| p.object).collect::<Vec<_>>()),
                    None => {
                        status(format!("waiting for {}…", sel.name.as_deref().unwrap_or(key)));
                        std::thread::sleep(Duration::from_secs(1));
                        continue;
                    }
                },
            };
            match create_tap(objects.as_deref(), &tx) {
                Ok(tap) => {
                    status(match &sel.name {
                        Some(n) => format!("capturing {n}"),
                        None => "capturing whole system".into(),
                    });
                    let ctx = unsafe { &*tap.ctx };
                    // Taps on specific processes don't follow newly spawned
                    // helpers; rebuild periodically if the process set changes.
                    let mut ticks = 0u32;
                    while !stop.load(Ordering::Relaxed) && ctx.alive.load(Ordering::Relaxed) {
                        std::thread::sleep(Duration::from_millis(100));
                        ticks += 1;
                        if ticks % 30 == 0 {
                            if let (Some(key), Some(prev)) = (&sel.id, &objects) {
                                let now: Option<Vec<AudioObjectID>> =
                                    groups().ok().and_then(|mut g| g.remove(key)).map(|p| p.iter().map(|p| p.object).collect());
                                if now.as_ref() != Some(prev) {
                                    break;
                                }
                            }
                        }
                    }
                    if !ctx.alive.load(Ordering::Relaxed) {
                        return;
                    }
                    drop(tap);
                }
                Err(e) => {
                    status(format!("capture: {e:#}"));
                    std::thread::sleep(Duration::from_secs(2));
                }
            }
        }
    }))
}
