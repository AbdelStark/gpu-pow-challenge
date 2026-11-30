//! Construction of the sandboxed worker command line.
//!
//! Linux: bubblewrap. An ALLOW-LIST of read-only system paths (not the host
//! root: read-only is not confidential, see docs/SECURITY-REVIEW.md H3), fresh
//! /dev with only the NVIDIA device nodes of the selected GPU, fresh /proc,
//! private /tmp and /dev/shm, no network, no IPC/UTS/cgroup/pid sharing, all
//! capabilities dropped, cleared environment, a seccomp filter that forbids new
//! processes (seccomp.rs), a single writable scratch directory, die-with-parent.

use std::path::{Path, PathBuf};
use std::process::Command;

pub struct SandboxSpec<'a> {
    pub solver: &'a Path,
    pub scratch: &'a Path,
    /// UUID of the GPU to expose (CUDA_VISIBLE_DEVICES), None for CPU-only runs.
    pub gpu_uuid: Option<&'a str>,
    /// /dev/nvidia<minor> of the selected GPU; None binds no GPU node (fail closed).
    pub gpu_minor: Option<u32>,
    pub user_namespace: bool,
    /// fd of a compiled seccomp filter for `bwrap --seccomp` (None: no filter).
    pub seccomp_fd: Option<i32>,
}

/// System paths visible (read-only) inside the sandbox: the loader, libraries,
/// toolchain runtime and the NVIDIA user-space driver live under these. Paths
/// that are symlinks on the host (merged-/usr distros) are recreated as
/// symlinks. Nothing else of the host filesystem is visible.
const SYSTEM_RO: &[&str] = &[
    "/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32", "/sys",
];
/// Individual /etc entries the dynamic loader and libc need.
const ETC_RO: &[&str] = &[
    "/etc/ld.so.cache",
    "/etc/ld.so.conf",
    "/etc/ld.so.conf.d",
    "/etc/alternatives",
    "/etc/localtime",
    "/etc/nsswitch.conf",
];

pub fn bwrap_path() -> Option<PathBuf> {
    std::env::var_os("PATH").and_then(|p| {
        std::env::split_paths(&p)
            .map(|d| d.join("bwrap"))
            .find(|c| c.is_file())
    })
}

/// Size caps (in decimal bytes, as required by `bwrap --size BYTES`) for
/// private tmpfs mounts. Large enough for CUDA/cuBLASLt runtime metadata, small
/// enough to stop a worker filling 50% of host RAM via `/dev/shm` or `/tmp`.
const TMP_TMPFS_BYTES: &str = "1073741824"; // 1 GiB
const SHM_TMPFS_BYTES: &str = "1073741824"; // 1 GiB
const RUN_TMPFS_BYTES: &str = "67108864"; // 64 MiB

/// Verify that `/dev/nvidia<minor>` exists on the host before launching a
/// sandboxed GPU worker (fail closed on misconfigured `TPOW_GPU_MINOR`).
pub fn validate_gpu_node(minor: u32) -> Result<(), String> {
    let p = PathBuf::from(format!("/dev/nvidia{minor}"));
    if p.exists() {
        Ok(())
    } else {
        Err(format!(
            "selected GPU device node {} does not exist",
            p.display()
        ))
    }
}

fn nvidia_nodes(minor: Option<u32>) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = ["/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools"]
        .iter()
        .map(PathBuf::from)
        .filter(|p| p.exists())
        .collect();
    // Fail closed: without a known minor no GPU node is exposed (binding
    // every /dev/nvidia<N> would hand the worker all GPUs of the host,
    // since CUDA_VISIBLE_DEVICES is only advisory). tpow-bench refuses to
    // start in that case; see docs/SECURITY-REVIEW.md H5.
    if let Some(m) = minor {
        let p = PathBuf::from(format!("/dev/nvidia{m}"));
        if p.exists() {
            v.push(p);
        }
    }
    v
}

fn env_paths(var: &str) -> Vec<String> {
    let Ok(val) = std::env::var(var) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for s in val.split(':').filter(|s| !s.is_empty()) {
        if s.starts_with('/') {
            out.push(s.to_string());
        } else {
            eprintln!(
                "warning: ignoring relative path {s:?} in {var} (sandbox requires absolute paths)"
            );
        }
    }
    out
}

/// Read-only binds: the system allow-list, the worker's LD_LIBRARY_PATH dirs
/// (e.g. a CUDA install under /opt), and operator extras (`TPOW_SANDBOX_RO`,
/// colon separated, for driver libraries in unusual places).
fn ro_paths() -> Vec<String> {
    let mut v: Vec<String> = SYSTEM_RO
        .iter()
        .chain(ETC_RO)
        .map(|s| s.to_string())
        .collect();
    v.extend(env_paths("TPOW_WORKER_LD_LIBRARY_PATH"));
    v.extend(env_paths("TPOW_SANDBOX_RO"));
    v
}

/// Paths inside the allow-list to mask (`TPOW_SANDBOX_HIDE`, colon separated,
/// e.g. a secrets directory or file under `/usr/local`). Paths outside the
/// allow-list are invisible anyway.
fn hidden_paths(bound: &[String], extra_hide: &[String]) -> Vec<String> {
    extra_hide
        .iter()
        .filter(|h| bound.iter().any(|b| Path::new(h).starts_with(b)))
        .cloned()
        .collect()
}

fn base_env(scratch: &Path, gpu_uuid: Option<&str>) -> Vec<(String, String)> {
    let s = scratch.display().to_string();
    let mut env = vec![
        ("PATH".into(), "/usr/local/bin:/usr/bin:/bin".into()),
        ("HOME".into(), s.clone()),
        ("TMPDIR".into(), s.clone()),
        ("CUDA_CACHE_PATH".into(), format!("{s}/.nv-cache")),
        ("LANG".into(), "C".into()),
    ];
    if let Ok(ld) = std::env::var("TPOW_WORKER_LD_LIBRARY_PATH") {
        env.push(("LD_LIBRARY_PATH".into(), ld));
    }
    match gpu_uuid {
        Some(u) => env.push(("CUDA_VISIBLE_DEVICES".into(), u.to_string())),
        None => env.push(("CUDA_VISIBLE_DEVICES".into(), "".into())),
    }
    env
}

/// Sandboxed command (bwrap).
pub fn bwrap_command(bwrap: &Path, spec: &SandboxSpec) -> Command {
    bwrap_command_with_hide(bwrap, spec, &env_paths("TPOW_SANDBOX_HIDE"))
}

fn bwrap_command_with_hide(bwrap: &Path, spec: &SandboxSpec, hide_list: &[String]) -> Command {
    let mut c = Command::new(bwrap);
    let scratch = spec.scratch.display().to_string();
    // The new root is an empty tmpfs; only allow-listed host paths appear.
    let ro = ro_paths();
    let mut bound = Vec::new();
    for p in &ro {
        let path = Path::new(p);
        match std::fs::symlink_metadata(path) {
            Ok(m) if m.file_type().is_symlink() && SYSTEM_RO.contains(&p.as_str()) => {
                if let Ok(t) = std::fs::read_link(path) {
                    c.args(["--symlink", &t.display().to_string(), p]);
                }
            }
            Ok(_) => {
                c.args(["--ro-bind", p, p]);
                bound.push(p.clone());
            }
            Err(_) => {}
        }
    }
    c.args(["--dev", "/dev", "--proc", "/proc"]);
    if spec.gpu_uuid.is_some() {
        for n in nvidia_nodes(spec.gpu_minor) {
            let s = n.display().to_string();
            c.args(["--dev-bind", &s, &s]);
        }
    }
    c.args([
        "--size",
        TMP_TMPFS_BYTES,
        "--tmpfs",
        "/tmp",
        "--size",
        SHM_TMPFS_BYTES,
        "--tmpfs",
        "/dev/shm",
        "--size",
        RUN_TMPFS_BYTES,
        "--tmpfs",
        "/run",
    ]);
    for hidden in hidden_paths(&bound, hide_list) {
        let hp = Path::new(&hidden);
        if hp.is_dir() {
            c.args(["--size", RUN_TMPFS_BYTES, "--tmpfs", &hidden]);
        } else if hp.is_file() {
            c.args(["--ro-bind", "/dev/null", &hidden]);
        }
    }
    // The solver binary is copied into the scratch dir before launch.
    c.args(["--bind", &scratch, &scratch]);
    // The new root is bwrap's tmpfs: make it read-only once every mount point
    // exists (scratch, /tmp, /dev/shm and /run stay writable mounts of their own).
    c.args(["--remount-ro", "/", "--chdir", &scratch]);
    c.args([
        "--unshare-net",
        "--unshare-ipc",
        "--unshare-uts",
        "--unshare-pid",
        "--unshare-cgroup-try",
    ]);
    if spec.user_namespace {
        c.args(["--unshare-user", "--uid", "65534", "--gid", "65534"]);
    }
    c.args([
        "--cap-drop",
        "ALL",
        "--new-session",
        "--die-with-parent",
        "--clearenv",
    ]);
    if let Some(fd) = spec.seccomp_fd {
        c.args(["--seccomp", &fd.to_string()]);
    }
    for (k, v) in base_env(spec.scratch, spec.gpu_uuid) {
        c.args(["--setenv", &k, &v]);
    }
    c.arg("--").arg(spec.solver);
    c
}

/// Unconfined command (development fallback only; never official).
pub fn plain_command(spec: &SandboxSpec) -> Command {
    let mut c = Command::new(spec.solver);
    c.current_dir(spec.scratch).env_clear();
    for (k, v) in base_env(spec.scratch, spec.gpu_uuid) {
        c.env(k, v);
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bwrap_argv_enforces_allowlist_tmpfs_caps_and_isolation() {
        let scratch = Path::new("/tmp/tpow-worker-test");
        let solver = Path::new("/tmp/tpow-worker-test/solver");
        let spec = SandboxSpec {
            solver,
            scratch,
            gpu_uuid: Some("GPU-test-uuid"),
            gpu_minor: None,
            user_namespace: true,
            seccomp_fd: Some(7),
        };
        let cmd = bwrap_command_with_hide(Path::new("/usr/bin/bwrap"), &spec, &[]);
        let args: Vec<String> = cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();

        // Must never bind the host root.
        for w in args.windows(3) {
            assert_ne!(w, ["--ro-bind", "/", "/"]);
        }
        // Bounded tmpfs mounts for /tmp, /dev/shm, /run.
        assert!(args
            .windows(4)
            .any(|w| w == ["--size", TMP_TMPFS_BYTES, "--tmpfs", "/tmp"]));
        assert!(args
            .windows(4)
            .any(|w| w == ["--size", SHM_TMPFS_BYTES, "--tmpfs", "/dev/shm"]));
        assert!(args
            .windows(4)
            .any(|w| w == ["--size", RUN_TMPFS_BYTES, "--tmpfs", "/run"]));
        // Fail closed: no /dev/nvidia<N> bound when minor is None.
        assert!(!args.iter().any(|a| a.starts_with("/dev/nvidia0")));
        // Required isolation flags + seccomp fd + remount-ro.
        for flag in [
            "--remount-ro",
            "--unshare-net",
            "--unshare-ipc",
            "--unshare-uts",
            "--unshare-pid",
            "--unshare-user",
            "--cap-drop",
            "--new-session",
            "--die-with-parent",
            "--clearenv",
        ] {
            assert!(args.iter().any(|a| a == flag), "missing {flag} in {args:?}");
        }
        assert!(args.windows(2).any(|w| w == ["--seccomp", "7"]));
        assert!(args
            .windows(3)
            .any(|w| w == ["--setenv", "CUDA_VISIBLE_DEVICES", "GPU-test-uuid"]));
        assert_eq!(args.last().unwrap(), "/tmp/tpow-worker-test/solver");
    }

    #[test]
    fn hide_masks_both_directories_and_files() {
        let scratch = Path::new("/tmp/tpow-worker-hide");
        let solver = Path::new("/tmp/tpow-worker-hide/solver");
        let spec = SandboxSpec {
            solver,
            scratch,
            gpu_uuid: None,
            gpu_minor: None,
            user_namespace: false,
            seccomp_fd: None,
        };
        // /usr/bin exists as a dir and /usr/bin/env exists as a file on both Linux and macOS.
        let hide = vec!["/usr/bin".to_string(), "/usr/bin/env".to_string()];
        let cmd = bwrap_command_with_hide(Path::new("/usr/bin/bwrap"), &spec, &hide);
        let args: Vec<String> = cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(args.windows(2).any(|w| w == ["--tmpfs", "/usr/bin"]));
        assert!(args
            .windows(3)
            .any(|w| w == ["--ro-bind", "/dev/null", "/usr/bin/env"]));
    }
}
