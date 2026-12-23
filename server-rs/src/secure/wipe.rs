//! Memory in a private process (secure mode, or an engine run with --private): every heap block is overwritten before
//! it is freed. Once turned on it stays on for the life of the process.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, Ordering};

static PRIVATE: AtomicBool = AtomicBool::new(false);

/// Whether this process keeps chats private: freed memory is overwritten, and log lines carry no text from requests,
/// replies or errors.
pub fn private() -> bool {
    PRIVATE.load(Ordering::Relaxed)
}

/// Make this process private: overwrite freed memory, write no core dump, and keep panic messages (which can quote
/// the text they were working on) down to their place in the source.
pub fn make_private() {
    PRIVATE.store(true, Ordering::Relaxed);
    let none = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    unsafe { libc::setrlimit(libc::RLIMIT_CORE, &none) };
    std::panic::set_hook(Box::new(|p| {
        let at = p.location().map(|l| format!(" at {}:{}", l.file(), l.line())).unwrap_or_default();
        eprintln!("eryth: internal error{at}");
    }));
}

/// The allocator of the server library: the system's, overwriting what it frees when `on` says so.
pub struct Wiping<A> {
    inner: A,
    on: fn() -> bool,
}

#[global_allocator]
static HEAP: Wiping<System> = Wiping { inner: System, on: private };

unsafe impl<A: GlobalAlloc> GlobalAlloc for Wiping<A> {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        self.inner.alloc(l)
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        self.inner.alloc_zeroed(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        if (self.on)() {
            // memset_s: a plain fill of memory about to be freed may be optimized away
            libc::memset_s(p.cast(), l.size(), 0, l.size());
        }
        self.inner.dealloc(p, l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, size: usize) -> *mut u8 {
        if !(self.on)() {
            return self.inner.realloc(p, l, size);
        }
        // the system's realloc may move the block and free the old one as it is
        let n = self.inner.alloc(Layout::from_size_align_unchecked(size, l.align()));
        if !n.is_null() {
            std::ptr::copy_nonoverlapping(p, n, l.size().min(size));
            self.dealloc(p, l);
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    thread_local!(static FREED: RefCell<Vec<Vec<u8>>> = const { RefCell::new(vec![]) });

    /// The system's allocator, noting what a block holds when it is freed.
    struct Watched;
    unsafe impl GlobalAlloc for Watched {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            System.alloc(l)
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            FREED.with(|f| f.borrow_mut().push(std::slice::from_raw_parts(p, l.size()).to_vec()));
            System.dealloc(p, l)
        }
    }

    fn freed(on: fn() -> bool) -> Vec<Vec<u8>> {
        let heap = Wiping { inner: Watched, on };
        let l = Layout::from_size_align(6, 1).unwrap();
        unsafe {
            let p = heap.alloc(l);
            p.copy_from(b"secret".as_ptr(), 6);
            let q = heap.realloc(p, l, 12); // the old block is freed here
            assert_eq!(std::slice::from_raw_parts(q, 6), b"secret");
            q.add(6).copy_from(b"secret".as_ptr(), 6);
            heap.dealloc(q, Layout::from_size_align(12, 1).unwrap());
        }
        FREED.with(|f| f.take())
    }

    #[test]
    fn freed_blocks_are_zero_in_a_private_process_only() {
        assert_eq!(freed(|| true), [vec![0; 6], vec![0; 12]]);
        assert_eq!(freed(|| false).last().unwrap(), b"secretsecret");
    }
}
