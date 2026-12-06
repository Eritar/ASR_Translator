//! Linux capture through the PulseAudio API (also served by PipeWire's
//! pipewire-pulse, so it works on both). Per-app capture records the monitor
//! of one sink input (`pa_stream_set_monitor_stream`); system capture
//! records `@DEFAULT_MONITOR@`. The server resamples to 16 kHz mono for us.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use anyhow::{Result, anyhow, bail};
use crossbeam_channel::Sender;
use libpulse_binding as pulse;
use pulse::callbacks::ListResult;
use pulse::context::{Context, FlagSet as CtxFlags, State as CtxState};
use pulse::def::BufferAttr;
use pulse::mainloop::standard::{IterateResult, Mainloop};
use pulse::sample::{Format, Spec};
use pulse::stream::{FlagSet as StreamFlags, PeekResult, State as StreamState, Stream};

use super::{Capture, RATE, Sink, SourceInfo, StatusFn};
use crate::config::SourceSel;

/// A connected context. Field order matters: the context must be dropped
/// (after disconnecting) before the mainloop it was created on, or libpulse
/// aborts with `Assertion '!e->dead' failed`.
struct Conn {
    ctx: Context,
    ml: Mainloop,
}

impl Drop for Conn {
    fn drop(&mut self) {
        self.ctx.disconnect();
    }
}

fn connect() -> Result<Conn> {
    let ml = Mainloop::new().ok_or_else(|| anyhow!("pulse mainloop"))?;
    let mut ctx = Context::new(&ml, "livecaption").ok_or_else(|| anyhow!("pulse context"))?;
    ctx.connect(None, CtxFlags::NOAUTOSPAWN, None)
        .map_err(|e| anyhow!("cannot connect to PulseAudio/PipeWire: {e}"))?;
    let mut c = Conn { ctx, ml };
    loop {
        match c.ml.iterate(true) {
            IterateResult::Success(_) => {}
            _ => bail!("pulse mainloop failed"),
        }
        match c.ctx.get_state() {
            CtxState::Ready => return Ok(c),
            CtxState::Failed | CtxState::Terminated => bail!("cannot connect to PulseAudio/PipeWire"),
            _ => {}
        }
    }
}

#[derive(Clone)]
struct App {
    index: u32,
    name: String,
    binary: String,
}

fn sink_inputs(c: &mut Conn) -> Result<Vec<App>> {
    let out = Rc::new(RefCell::new(Vec::new()));
    let done = Rc::new(Cell::new(false));
    let (o, d) = (out.clone(), done.clone());
    let _op = c.ctx.introspect().get_sink_input_info_list(move |r| match r {
        ListResult::Item(i) => {
            let name = i
                .proplist
                .get_str("application.name")
                .or_else(|| i.name.as_ref().map(|n| n.to_string()))
                .unwrap_or_else(|| format!("stream {}", i.index));
            let binary = i.proplist.get_str("application.process.binary").unwrap_or_default();
            o.borrow_mut().push(App { index: i.index, name, binary });
        }
        ListResult::End | ListResult::Error => d.set(true),
    });
    while !done.get() {
        if !matches!(c.ml.iterate(true), IterateResult::Success(_)) {
            bail!("pulse mainloop failed");
        }
    }
    Ok(out.take())
}

fn label(a: &App) -> String {
    if a.binary.is_empty() || a.name.eq_ignore_ascii_case(&a.binary) {
        a.name.clone()
    } else {
        format!("{} ({})", a.name, a.binary)
    }
}

pub fn list_apps() -> Result<Vec<SourceInfo>> {
    let mut c = connect()?;
    Ok(sink_inputs(&mut c)?
        .iter()
        .map(|a| SourceInfo { id: Some(a.index.to_string()), name: label(a) })
        .collect())
}

/// Find the sink input for `sel`: same index if it still exists, else the
/// same app by name (streams get a new index each time an app reopens one).
fn resolve(apps: &[App], sel: &SourceSel) -> Option<App> {
    let by_id = sel.id.as_ref().and_then(|id| apps.iter().find(|a| a.index.to_string() == *id));
    let by_name = || {
        let name = sel.name.as_deref()?;
        apps.iter().find(|a| label(a) == name || a.name == name || a.binary == name)
    };
    by_id.or_else(by_name).cloned()
}

pub fn start(sel: &SourceSel, tx: Sender<Vec<f32>>, status: StatusFn) -> Result<Capture> {
    // Fail fast if there's no sound server at all.
    drop(connect()?);
    let sel = sel.clone();
    Ok(Capture::spawn("pulse-capture", move |stop| {
        let mut sink = Sink::new(RATE, 1, tx);
        // Only report status changes (the wait loop polls 4×/s).
        let last = parking_lot::Mutex::new(String::new());
        let status: StatusFn = {
            let status = status.clone();
            std::sync::Arc::new(move |s: String| {
                let mut l = last.lock();
                if *l != s {
                    *l = s.clone();
                    status(s);
                }
            })
        };
        let mut conn: Option<Conn> = None;
        while !stop.load(Ordering::Relaxed) {
            let c = match conn.take() {
                Some(c) => c,
                None => match connect() {
                    Ok(c) => c,
                    Err(e) => {
                        status(format!("capture: {e:#}"));
                        std::thread::sleep(Duration::from_secs(1));
                        continue;
                    }
                },
            };
            match record(c, &sel, &mut sink, &stop, &status) {
                Ok((true, _)) => return, // receiver gone
                Ok((false, c)) => conn = c,
                Err(e) => status(format!("capture: {e:#}")),
            }
            // Target app not playing (yet) or stream ended: poll again soon.
            std::thread::sleep(Duration::from_millis(250));
        }
    }))
}

/// Record until the stream ends or `stop`. Returns (downstream closed,
/// connection to reuse while waiting for the app).
fn record(
    mut c: Conn,
    sel: &SourceSel,
    sink: &mut Sink,
    stop: &std::sync::atomic::AtomicBool,
    status: &StatusFn,
) -> Result<(bool, Option<Conn>)> {
    let target = if sel.id.is_some() || sel.name.is_some() {
        let apps = sink_inputs(&mut c)?;
        match resolve(&apps, sel) {
            Some(a) => Some(a),
            None => {
                status(format!("waiting for {} to play audio…", sel.name.as_deref().unwrap_or("app")));
                return Ok((false, Some(c)));
            }
        }
    } else {
        None
    };
    let spec = Spec { format: Format::F32le, channels: 1, rate: RATE };
    let mut stream = Stream::new(&mut c.ctx, "livecaption capture", &spec, None).ok_or_else(|| anyhow!("pulse stream"))?;
    if let Some(a) = &target {
        stream.set_monitor_stream(a.index).map_err(|e| anyhow!("monitor stream: {e}"))?;
    }
    // ~20 ms fragments keep capture latency low.
    let attr = BufferAttr {
        maxlength: u32::MAX,
        tlength: u32::MAX,
        prebuf: u32::MAX,
        minreq: u32::MAX,
        fragsize: (RATE / 50) * 4,
    };
    let dev = if target.is_some() { None } else { Some("@DEFAULT_MONITOR@") };
    stream
        .connect_record(dev, Some(&attr), StreamFlags::ADJUST_LATENCY | StreamFlags::DONT_MOVE)
        .map_err(|e| anyhow!("connect record: {e}"))?;
    status(match &target {
        Some(a) => format!("capturing {}", label(a)),
        None => "capturing whole system".into(),
    });
    let mut samples: Vec<f32> = Vec::with_capacity(4096);
    while !stop.load(Ordering::Relaxed) {
        if !matches!(c.ml.iterate(false), IterateResult::Success(_)) {
            bail!("pulse mainloop failed");
        }
        match stream.get_state() {
            StreamState::Failed | StreamState::Terminated => {
                status("audio stream ended; waiting…".into());
                return Ok((false, None));
            }
            StreamState::Ready => {}
            _ => {
                std::thread::sleep(Duration::from_millis(5));
                continue;
            }
        }
        let mut got = false;
        loop {
            match stream.peek() {
                Ok(PeekResult::Empty) => break,
                Ok(PeekResult::Hole(_)) => {
                    let _ = stream.discard();
                }
                Ok(PeekResult::Data(d)) => {
                    samples.clear();
                    samples.extend(d.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])));
                    let _ = stream.discard();
                    got = true;
                    if !sink.push(&samples) {
                        return Ok((true, None));
                    }
                }
                Err(e) => bail!("peek: {e}"),
            }
        }
        if !got {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    let _ = stream.disconnect();
    Ok((false, None))
}
