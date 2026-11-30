//! Seccomp policy for workers: threads yes, new processes no.
//!
//! Why: the CPU budget of the GPU-only tracks is measured from `/proc`
//! (procstat.rs). Threads, including exited ones, stay in their process's
//! counters, but a child *process* that is auto-reaped (parent ignores
//! SIGCHLD) takes its CPU time with it: Linux adds a child's time to the
//! parent's `cutime/cstime` only in `wait()`. A worker could therefore burn any
//! number of CPU cores in short-lived children without being charged
//! (docs/SECURITY-REVIEW.md, H1). Forbidding process creation closes this for
//! every accounting method, and the protocol never needs a second process.
//!
//! The filter (classic BPF, as consumed by `bwrap --seccomp FD` and by
//! `seccomp(SECCOMP_SET_MODE_FILTER)`):
//!   * foreign architecture (e.g. i386 `int 0x80` on x86_64) or x32 ABI -> EPERM
//!   * `fork`, `vfork`                                                   -> EPERM
//!   * `clone` without CLONE_THREAD                                      -> EPERM
//!   * `clone3` -> ENOSYS (its flags live in memory, which BPF cannot read;
//!     glibc then falls back to `clone`, so pthread_create keeps working)
//!   * everything else                                                    -> allowed

const BPF_LD_W_ABS: u16 = 0x20;
const BPF_JEQ_K: u16 = 0x15;
const BPF_JGE_K: u16 = 0x35;
const BPF_JSET_K: u16 = 0x45;
const BPF_RET_K: u16 = 0x06;

const SECCOMP_RET_ALLOW: u32 = 0x7fff_0000;
const SECCOMP_RET_ERRNO: u32 = 0x0005_0000;
const EPERM: u32 = 1;
const ENOSYS: u32 = 38;
const CLONE_THREAD: u32 = 0x0001_0000;

// struct seccomp_data { int nr; __u32 arch; __u64 instruction_pointer; __u64 args[6]; }
const OFF_NR: u32 = 0;
const OFF_ARCH: u32 = 4;
const OFF_ARG0_LO: u32 = 16; // little-endian low word of args[0] (clone flags)

struct Arch {
    audit: u32,
    x32_bit: bool,
    fork: Option<u32>,
    vfork: Option<u32>,
    clone: u32,
    clone3: u32,
}

#[cfg(target_arch = "x86_64")]
const ARCH: Option<Arch> = Some(Arch { audit: 0xC000_003E, x32_bit: true, fork: Some(57), vfork: Some(58), clone: 56, clone3: 435 });
#[cfg(target_arch = "aarch64")]
const ARCH: Option<Arch> = Some(Arch { audit: 0xC000_00B7, x32_bit: false, fork: None, vfork: None, clone: 220, clone3: 435 });
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
const ARCH: Option<Arch> = None;

#[derive(Clone, Copy)]
enum Jump {
    Next,
    Allow,
    Deny,
    NoSys,
    CheckClone,
}

enum Ins {
    Ld(u32),
    J(u16, u32, Jump, Jump),
    Ret(u32),
    Label(Jump),
}

/// The compiled filter as `struct sock_filter[]` (8 bytes per instruction),
/// or `None` on architectures without a policy.
pub fn no_new_processes_filter() -> Option<Vec<u8>> {
    let a = ARCH?;
    let mut p = vec![
        Ins::Ld(OFF_ARCH),
        Ins::J(BPF_JEQ_K, a.audit, Jump::Next, Jump::Deny),
        Ins::Ld(OFF_NR),
    ];
    if a.x32_bit {
        p.push(Ins::J(BPF_JGE_K, 0x4000_0000, Jump::Deny, Jump::Next));
    }
    for nr in [a.fork, a.vfork].into_iter().flatten() {
        p.push(Ins::J(BPF_JEQ_K, nr, Jump::Deny, Jump::Next));
    }
    p.push(Ins::J(BPF_JEQ_K, a.clone3, Jump::NoSys, Jump::Next));
    p.push(Ins::J(BPF_JEQ_K, a.clone, Jump::CheckClone, Jump::Allow));
    p.push(Ins::Label(Jump::CheckClone));
    p.push(Ins::Ld(OFF_ARG0_LO));
    p.push(Ins::J(BPF_JSET_K, CLONE_THREAD, Jump::Allow, Jump::Deny));
    p.push(Ins::Label(Jump::Allow));
    p.push(Ins::Ret(SECCOMP_RET_ALLOW));
    p.push(Ins::Label(Jump::Deny));
    p.push(Ins::Ret(SECCOMP_RET_ERRNO | EPERM));
    p.push(Ins::Label(Jump::NoSys));
    p.push(Ins::Ret(SECCOMP_RET_ERRNO | ENOSYS));
    Some(assemble(&p))
}

fn assemble(p: &[Ins]) -> Vec<u8> {
    // Resolve labels to instruction indices.
    let mut idx = 0usize;
    let mut labels = std::collections::HashMap::new();
    for ins in p {
        match ins {
            Ins::Label(l) => {
                labels.insert(*l as u8, idx);
            }
            _ => idx += 1,
        }
    }
    let mut out = Vec::new();
    let mut pc = 0usize;
    for ins in p {
        let (code, jt, jf, k): (u16, u8, u8, u32) = match ins {
            Ins::Label(_) => continue,
            Ins::Ld(off) => (BPF_LD_W_ABS, 0, 0, *off),
            Ins::Ret(v) => (BPF_RET_K, 0, 0, *v),
            Ins::J(code, k, t, f) => {
                let rel = |j: Jump| -> u8 {
                    match j {
                        Jump::Next => 0,
                        l => {
                            let target = labels[&(l as u8)];
                            assert!(target > pc, "BPF jumps must go forward");
                            u8::try_from(target - pc - 1).expect("BPF jump too far")
                        }
                    }
                };
                (*code, rel(*t), rel(*f), *k)
            }
        };
        out.extend_from_slice(&code.to_ne_bytes());
        out.push(jt);
        out.push(jf);
        out.extend_from_slice(&k.to_ne_bytes());
        pc += 1;
    }
    out
}

/// Install the filter on the calling thread (for `pre_exec` in the
/// unsandboxed development path). Async-signal-safe: no allocation.
///
/// # Safety
/// Call only in a freshly forked child before `exec`; `prog` must outlive the call.
pub unsafe fn install(prog: &[u8]) -> std::io::Result<()> {
    #[repr(C)]
    struct SockFprog {
        len: u16,
        filter: *const u8,
    }
    let fprog = SockFprog { len: (prog.len() / 8) as u16, filter: prog.as_ptr() };
    if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
        return Err(std::io::Error::last_os_error());
    }
    const SECCOMP_SET_MODE_FILTER: libc::c_long = 1;
    if libc::syscall(libc::SYS_seccomp, SECCOMP_SET_MODE_FILTER, 0 as libc::c_long, &fprog as *const SockFprog) != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// The filter in an inheritable memfd, positioned at offset 0, for `bwrap --seccomp FD`.
pub fn filter_memfd(prog: &[u8]) -> std::io::Result<std::os::fd::OwnedFd> {
    use std::io::{Seek, Write};
    use std::os::fd::{FromRawFd, OwnedFd};
    // No MFD_CLOEXEC: bwrap must inherit it.
    let fd = unsafe { libc::memfd_create(c"tpow-seccomp".as_ptr(), 0) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    let owned = unsafe { OwnedFd::from_raw_fd(fd) };
    let mut f = std::fs::File::from(owned);
    f.write_all(prog)?;
    f.seek(std::io::SeekFrom::Start(0))?;
    Ok(f.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::process::CommandExt;
    use std::process::Command;

    fn run_filtered(script: &str) -> std::process::Output {
        let prog = no_new_processes_filter().expect("supported arch");
        let mut c = Command::new("/bin/sh");
        c.args(["-c", script]);
        unsafe {
            c.pre_exec(move || install(&prog));
        }
        c.output().unwrap()
    }

    #[test]
    fn filter_blocks_processes_but_not_threads() {
        if ARCH.is_none() {
            return;
        }
        // A single exec is fine (no new process).
        let o = run_filtered("exec /bin/echo single-exec-ok");
        assert!(String::from_utf8_lossy(&o.stdout).contains("single-exec-ok"), "{o:?}");
        // The shell must fork to run a command and then continue: blocked.
        let o = run_filtered("/bin/echo child; echo parent-continued");
        let out = String::from_utf8_lossy(&o.stdout);
        assert!(!out.contains("child"), "fork was not blocked: {o:?}");
        // Threads still work under the filter.
        let prog = no_new_processes_filter().unwrap();
        let h = std::thread::spawn(move || {
            // Install on this thread only, then spawn a grandchild thread.
            unsafe { install(&prog).unwrap() };
            std::thread::spawn(|| 41 + 1).join().unwrap()
        });
        assert_eq!(h.join().unwrap(), 42);
    }
}
