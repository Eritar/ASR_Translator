//! Make sure llama-server never outlives us.
//!
//! * Normal exit: `Server`'s Drop kills it.
//! * Windows: the child is put in a kill-on-close job object, so the OS
//!   kills it as soon as our process dies for any reason.
//! * Elsewhere, a crash or `kill` leaves it running. Every server we start is
//!   recorded as `<cache>/llama/pids/<server pid>` containing our pid; on the
//!   next start, servers whose owner is gone are killed. Servers belonging to
//!   another running instance are left alone.

use std::path::PathBuf;
use std::sync::Mutex;

use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System};

/// Servers started by this process and still running.
static LIVE: Mutex<Vec<u32>> = Mutex::new(Vec::new());

/// On SIGINT/SIGTERM/SIGHUP (Ctrl-C on Windows), kill our servers before
/// exiting: destructors don't run when a signal ends the process.
pub fn install_signal_handler() {
    let r = ctrlc::set_handler(|| {
        log::warn!("termination signal received (SIGINT/SIGTERM/SIGHUP or Ctrl-C); shutting down");
        kill_all();
        std::process::exit(130);
    });
    if let Err(e) = r {
        log::warn!("signal handler: {e}");
    }
}

fn kill_all() {
    let pids: Vec<u32> = LIVE.lock().map(|v| v.clone()).unwrap_or_default();
    if pids.is_empty() {
        return;
    }
    let Ok(mut sys) = System::new() else { return };
    let list: Vec<Pid> = pids.iter().map(|&p| Pid::from_u32(p)).collect();
    sys.refresh_processes_specifics(ProcessesToUpdate::Some(&list), true, ProcessRefreshKind::nothing());
    for p in &pids {
        if let Some(proc_) = sys.process(Pid::from_u32(*p)) {
            proc_.kill();
        }
        unregister(*p);
    }
}

fn pid_dir() -> PathBuf {
    crate::models::cache_dir().join("llama").join("pids")
}

/// Kill servers left behind by instances that are no longer running.
pub fn reap_orphans() {
    let Ok(entries) = std::fs::read_dir(pid_dir()) else { return };
    let Ok(mut sys) = System::new() else { return };
    sys.refresh_processes_specifics(ProcessesToUpdate::All, true, ProcessRefreshKind::nothing());
    for e in entries.flatten() {
        let path = e.path();
        let Some(server) = path.file_name().and_then(|n| n.to_str()).and_then(|n| n.parse::<u32>().ok()) else {
            continue;
        };
        let owner = std::fs::read_to_string(&path).ok().and_then(|s| s.trim().parse::<u32>().ok());
        if owner.is_some_and(|o| sys.process(Pid::from_u32(o)).is_some()) {
            continue; // another live instance
        }
        if let Some(p) = sys.process(Pid::from_u32(server)) {
            // Guard against pid reuse: only kill llama-server.
            if p.name().to_string_lossy().starts_with("llama-server") {
                log::warn!("killing orphaned llama-server (pid {server})");
                p.kill();
            }
        }
        let _ = std::fs::remove_file(&path);
    }
}

/// Record a freshly started server (and on Windows, tie its life to ours).
pub fn register(child: &std::process::Child) {
    let dir = pid_dir();
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(dir.join(child.id().to_string()), std::process::id().to_string());
    if let Ok(mut v) = LIVE.lock() {
        v.push(child.id());
    }
    #[cfg(windows)]
    win::kill_on_exit(child);
}

pub fn unregister(server_pid: u32) {
    if let Ok(mut v) = LIVE.lock() {
        v.retain(|&p| p != server_pid);
    }
    let _ = std::fs::remove_file(pid_dir().join(server_pid.to_string()));
}

#[cfg(windows)]
mod win {
    use std::os::windows::io::AsRawHandle;
    use std::sync::OnceLock;

    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JobObjectExtendedLimitInformation, SetInformationJobObject,
    };

    struct Job(HANDLE);
    unsafe impl Send for Job {}
    unsafe impl Sync for Job {}

    /// One job for the whole process. Its handle is never closed, so it is
    /// closed by the OS when we exit, which kills every process in it.
    fn job() -> Option<HANDLE> {
        static JOB: OnceLock<Option<Job>> = OnceLock::new();
        JOB.get_or_init(|| unsafe {
            let h = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if h.is_null() {
                return None;
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                h,
                JobObjectExtendedLimitInformation,
                &info as *const _ as *const _,
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            (ok != 0).then_some(Job(h))
        })
        .as_ref()
        .map(|j| j.0)
    }

    pub fn kill_on_exit(child: &std::process::Child) {
        if let Some(j) = job() {
            unsafe {
                if AssignProcessToJobObject(j, child.as_raw_handle() as HANDLE) == 0 {
                    log::warn!("could not attach llama-server to job object");
                }
            }
        }
    }
}
