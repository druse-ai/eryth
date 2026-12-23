//! Access control lists of macOS: permissions besides the mode bits, which `ls -l` shows only as a "+".

use std::ffi::{c_char, c_int, c_void, CString};
use std::io::{Error, ErrorKind};
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

extern "C" {
    fn acl_get_fd_np(fd: c_int, kind: c_int) -> *mut c_void;
    fn acl_get_link_np(path: *const c_char, kind: c_int) -> *mut c_void;
    fn acl_set_link_np(path: *const c_char, kind: c_int, acl: *mut c_void) -> c_int;
    fn acl_init(count: c_int) -> *mut c_void;
    fn acl_get_entry(acl: *mut c_void, which: c_int, entry: *mut *mut c_void) -> c_int;
    fn acl_get_tag_type(entry: *mut c_void, tag: *mut c_int) -> c_int;
    fn acl_free(p: *mut c_void) -> c_int;
}

const ACL_TYPE_EXTENDED: c_int = 0x100;
const ACL_FIRST_ENTRY: c_int = 0;
const ACL_NEXT_ENTRY: c_int = -1;
const ACL_EXTENDED_DENY: c_int = 2;

pub enum Of<'a> {
    Path(&'a Path),
    File(&'a std::fs::File),
}

/// An acl_t, freed when dropped.
struct Acl(*mut c_void);

impl Drop for Acl {
    fn drop(&mut self) {
        unsafe { acl_free(self.0) };
    }
}

fn c_path(p: &Path) -> Result<CString, Error> {
    CString::new(p.as_os_str().as_bytes()).map_err(|_| ErrorKind::InvalidInput.into())
}

/// Err when an entry gives somebody access: the owner needs none, so it is for others. Entries that only take access
/// away are fine.
pub fn check(of: Of) -> Result<(), String> {
    let acl = match of {
        Of::Path(p) => {
            let p = c_path(p).map_err(|e| e.to_string())?;
            unsafe { acl_get_link_np(p.as_ptr(), ACL_TYPE_EXTENDED) }
        }
        Of::File(f) => unsafe { acl_get_fd_np(f.as_raw_fd(), ACL_TYPE_EXTENDED) },
    };
    if acl.is_null() {
        let e = Error::last_os_error();
        // no list, or a file system without them
        return match e.raw_os_error() {
            Some(libc::ENOENT | libc::ENOTSUP | libc::EOPNOTSUPP) => Ok(()),
            _ => Err(format!("its access control list cannot be read: {e}")),
        };
    }
    let acl = Acl(acl);
    let (mut entry, mut which) = (std::ptr::null_mut(), ACL_FIRST_ENTRY);
    while unsafe { acl_get_entry(acl.0, which, &mut entry) } == 0 {
        let mut tag = 0;
        if unsafe { acl_get_tag_type(entry, &mut tag) } != 0 || tag != ACL_EXTENDED_DENY {
            return Err("an access control list lets others in; remove it with chmod -N".into());
        }
        which = ACL_NEXT_ENTRY;
    }
    Ok(())
}

/// Remove the list of something just made.
pub fn clear(path: &Path) -> Result<(), Error> {
    if check(Of::Path(path)).is_ok() {
        return Ok(());
    }
    let p = c_path(path)?;
    let none = Acl(unsafe { acl_init(1) });
    if none.0.is_null() || unsafe { acl_set_link_np(p.as_ptr(), ACL_TYPE_EXTENDED, none.0) } != 0 {
        return Err(Error::last_os_error());
    }
    Ok(())
}
