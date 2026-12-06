//! Windows capture via WASAPI. Per-app uses process loopback
//! (Windows 10 build 20348+ / Windows 11), which captures the app and its child
//! processes; system uses loopback on the default render device.

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::Ordering;
use std::time::Duration;

use anyhow::{Result, anyhow};
use crossbeam_channel::Sender;
use sysinfo::{Pid, ProcessRefreshKind, RefreshKind, System};
use wasapi::{AudioClient, DeviceEnumerator, Direction, SampleType, StreamMode, WaveFormat, initialize_mta};

use super::{Capture, RATE, Sink, SourceInfo, StatusFn};
use crate::config::SourceSel;

fn processes() -> Option<System> {
    System::new_with_specifics(RefreshKind::nothing().with_processes(ProcessRefreshKind::nothing())).ok()
}

fn proc_name(sys: &Option<System>, pid: u32) -> String {
    sys.as_ref()
        .and_then(|s| s.process(Pid::from_u32(pid)))
        .map(|p| p.name().to_string_lossy().trim_end_matches(".exe").to_string())
        .unwrap_or_else(|| format!("pid {pid}"))
}

/// Processes with an audio session on any render device. For apps with
/// several processes (browsers), the session owner is usually a child; we
/// report the top-most ancestor of the same executable so process-tree
/// capture includes all of them.
pub fn list_apps() -> Result<Vec<SourceInfo>> {
    let _ = initialize_mta();
    let sys = processes();
    let en = DeviceEnumerator::new().map_err(|e| anyhow!("{e}"))?;
    let devices = en.get_device_collection(Direction::Render).map_err(|e| anyhow!("{e}"))?;
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for dev in &devices {
        let Ok(dev) = dev else { continue };
        let Ok(mgr) = dev.get_iaudiosessionmanager() else { continue };
        let Ok(sessions) = mgr.get_audiosessionenumerator() else { continue };
        for ctl in &sessions {
            let Ok(ctl) = ctl else { continue };
            let Ok(mut pid) = ctl.get_process_id() else { continue };
            if pid == 0 {
                continue; // system sounds
            }
            let name = proc_name(&sys, pid);
            // Climb to the root process of the same executable.
            while let Some(parent) = sys.as_ref().and_then(|s| s.process(Pid::from_u32(pid))).and_then(|p| p.parent()) {
                if proc_name(&sys, parent.as_u32()) == name {
                    pid = parent.as_u32();
                } else {
                    break;
                }
            }
            if seen.insert(pid) {
                out.push(SourceInfo { id: Some(pid.to_string()), name });
            }
        }
    }
    Ok(out)
}

fn resolve_pid(sel: &SourceSel) -> Option<u32> {
    let sys = processes();
    if let Some(pid) = sel.id.as_ref().and_then(|s| s.parse::<u32>().ok()) {
        if sys.as_ref().is_some_and(|s| s.process(Pid::from_u32(pid)).is_some()) {
            return Some(pid);
        }
    }
    let name = sel.name.as_deref()?;
    list_apps().ok()?.into_iter().find(|a| a.name == name).and_then(|a| a.id?.parse().ok())
}

pub fn start(sel: &SourceSel, tx: Sender<Vec<f32>>, status: StatusFn) -> Result<Capture> {
    let sel = sel.clone();
    Ok(Capture::spawn("wasapi-capture", move |stop| {
        while !stop.load(Ordering::Relaxed) {
            let pid = if sel.id.is_some() || sel.name.is_some() {
                match resolve_pid(&sel) {
                    Some(p) => Some(p),
                    None => {
                        status(format!("waiting for {}…", sel.name.as_deref().unwrap_or("app")));
                        std::thread::sleep(Duration::from_secs(1));
                        continue;
                    }
                }
            } else {
                None
            };
            match capture(pid, &tx, &stop, &status) {
                Ok(true) => return,
                Ok(false) => {}
                Err(e) => status(format!("capture: {e:#}")),
            }
            std::thread::sleep(Duration::from_secs(1));
        }
    }))
}

fn open_client(pid: Option<u32>) -> Result<AudioClient> {
    Ok(match pid {
        Some(p) => AudioClient::new_application_loopback_client(p, true).map_err(|e| anyhow!("process loopback: {e}"))?,
        None => {
            let en = DeviceEnumerator::new().map_err(|e| anyhow!("{e}"))?;
            let dev = en.get_default_device(Direction::Render).map_err(|e| anyhow!("{e}"))?;
            dev.get_iaudioclient().map_err(|e| anyhow!("{e}"))?
        }
    })
}

/// Ok(true) = downstream closed.
fn capture(pid: Option<u32>, tx: &Sender<Vec<f32>>, stop: &std::sync::atomic::AtomicBool, status: &StatusFn) -> Result<bool> {
    let _ = initialize_mta();
    // Ask WASAPI to convert to 16 kHz mono; fall back to 48 kHz stereo and
    // resample ourselves if the endpoint refuses.
    let mut client = open_client(pid)?;
    let mode = StreamMode::EventsShared { autoconvert: true, buffer_duration_hns: 0 };
    let (fmt, rate, ch) = {
        let f = WaveFormat::new(32, 32, SampleType::Float, RATE as usize, 1, None);
        match client.initialize_client(&f, Direction::Capture, mode, None) {
            Ok(()) => (f, RATE, 1usize),
            Err(e) => {
                log::info!("16 kHz mono capture refused ({e}); using 48 kHz stereo");
                client = open_client(pid)?;
                let f = WaveFormat::new(32, 32, SampleType::Float, 48_000, 2, None);
                client.initialize_client(&f, Direction::Capture, mode, None).map_err(|e| anyhow!("initialize: {e}"))?;
                (f, 48_000, 2usize)
            }
        }
    };
    let block_align = fmt.get_blockalign() as usize;
    let event = client.set_get_eventhandle().map_err(|e| anyhow!("{e}"))?;
    let cap = client.get_audiocaptureclient().map_err(|e| anyhow!("{e}"))?;
    client.start_stream().map_err(|e| anyhow!("{e}"))?;
    status(match pid {
        Some(p) => format!("capturing {}", proc_name(&processes(), p)),
        None => "capturing whole system".into(),
    });
    let mut sink = Sink::new(rate, ch, tx.clone());
    let mut q: VecDeque<u8> = VecDeque::new();
    let mut samples: Vec<f32> = Vec::new();
    while !stop.load(Ordering::Relaxed) {
        // Loopback delivers no packets (and no events) while nothing plays.
        let _ = event.wait_for_event(100);
        loop {
            let n = cap.get_next_packet_size().map_err(|e| anyhow!("{e}"))?.unwrap_or(0);
            if n == 0 {
                break;
            }
            cap.read_from_device_to_deque(&mut q).map_err(|e| anyhow!("{e}"))?;
        }
        let whole = q.len() / block_align * block_align;
        if whole == 0 {
            continue;
        }
        samples.clear();
        let bytes: Vec<u8> = q.drain(..whole).collect();
        samples.extend(bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])));
        if !sink.push(&samples) {
            let _ = client.stop_stream();
            return Ok(true);
        }
    }
    let _ = client.stop_stream();
    Ok(false)
}
