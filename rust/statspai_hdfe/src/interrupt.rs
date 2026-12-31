//! Ctrl-C while a kernel runs.
//!
//! Python only notes a signal; the handler runs when the main thread is
//! back in the interpreter, which without this module is after the kernel
//! has finished. [`run`] keeps the calling thread out of the kernel: the
//! work goes to the crate's pool and the caller wakes every [`POLL`] to let
//! Python run its signal handlers. When one raises (``KeyboardInterrupt``)
//! the kernel is asked to stop, its result is dropped and the exception is
//! returned.
//!
//! Kernels look at [`Cancel::requested`] once per sweep. A request makes
//! them leave their loops early; it never changes a result that is
//! returned, because a cancelled result is not returned.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Duration;

use pyo3::prelude::*;

use crate::pool;

/// How often the waiting thread lets Python look at pending signals.
const POLL: Duration = Duration::from_millis(50);

/// A request to stop, shared by the threads of one kernel call.
#[derive(Default)]
pub struct Cancel(AtomicBool);

impl Cancel {
    pub fn request(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    #[inline]
    pub fn requested(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

/// Set once the kernel has returned or panicked.
#[derive(Default)]
struct Finished {
    flag: Mutex<bool>,
    changed: Condvar,
}

impl Finished {
    /// Wait for at most ``limit``; true once the kernel is done.
    fn wait(&self, limit: Duration) -> bool {
        let flag = self.flag.lock().unwrap_or_else(|e| e.into_inner());
        let (flag, _) = self
            .changed
            .wait_timeout_while(flag, limit, |done| !*done)
            .unwrap_or_else(|e| e.into_inner());
        *flag
    }
}

/// Sets the flag when dropped, so that a panic in the kernel ends the wait
/// too (the pool's scope then passes the panic on).
struct SetOnDrop<'a>(&'a Finished);

impl Drop for SetOnDrop<'_> {
    fn drop(&mut self) {
        *self.0.flag.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.0.changed.notify_all();
    }
}

/// Run ``kernel`` on the crate's pool, calling ``poll`` every [`POLL`]
/// until it is done. The first error of ``poll`` cancels the kernel.
fn run_polled<R: Send, E>(
    kernel: impl FnOnce(&Cancel) -> R + Send,
    mut poll: impl FnMut() -> Result<(), E>,
) -> Result<R, E> {
    let cancel = Cancel::default();
    let finished = Finished::default();
    let mut result: Option<R> = None;
    let mut raised: Option<E> = None;
    {
        let (slot, cancel, finished) = (&mut result, &cancel, &finished);
        pool::in_place_scope(|s| {
            s.spawn(move |_| {
                let _done = SetOnDrop(finished);
                *slot = Some(kernel(cancel));
            });
            while !finished.wait(POLL) {
                if raised.is_none() {
                    if let Err(e) = poll() {
                        cancel.request();
                        raised = Some(e);
                    }
                }
            }
        });
    }
    match raised {
        Some(e) => Err(e),
        None => Ok(result.expect("the kernel has returned")),
    }
}

/// Run ``kernel`` on the crate's pool with the GIL released. A signal
/// handler that raises stops it, and its exception is returned.
pub fn run<R: Send>(
    py: Python<'_>,
    kernel: impl FnOnce(&Cancel) -> R + Send,
) -> PyResult<R> {
    py.allow_threads(|| run_polled(kernel, || Python::with_gil(|py| py.check_signals())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn returns_the_result_without_polling_a_short_kernel() {
        let mut polls = 0;
        let r: Result<i32, ()> = run_polled(
            |_| 7,
            || {
                polls += 1;
                Ok(())
            },
        );
        assert_eq!(r, Ok(7));
        assert_eq!(polls, 0);
    }

    #[test]
    fn an_error_stops_the_kernel() {
        let start = Instant::now();
        let r: Result<(), &str> = run_polled(
            |c| {
                while !c.requested() && start.elapsed() < Duration::from_secs(20) {
                    std::thread::sleep(Duration::from_millis(1));
                }
            },
            || Err("stop"),
        );
        assert_eq!(r, Err("stop"));
        assert!(start.elapsed() < Duration::from_secs(10));
    }

    #[test]
    fn a_panic_ends_the_wait() {
        let r = std::panic::catch_unwind(|| {
            let _: Result<(), ()> = run_polled(|_| panic!("kernel"), || Ok(()));
        });
        assert!(r.is_err());
    }
}
