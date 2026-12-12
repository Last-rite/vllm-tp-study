// Build with build.sh. policy.rs is extracted byte-for-byte from the upstream commit.
extern crate self as tracing;
#[macro_export]
macro_rules! info { ($($args:tt)*) => { eprintln!($($args)*) } }
mod policy;
mod dynamic_sched {
    // Outside this experiment. Fail closed if an unexpected policy calls the stub.
    pub fn plan(
        _: &[usize],
        _: &[(u64, u64)],
        _: impl FnMut(u64) -> Option<Vec<Option<u64>>>,
    ) -> Option<(u64, Vec<u64>, Vec<Option<u64>>)> {
        panic!("dynamic scheduler not linked")
    }
}
use policy::{assign_with_reservations_for_home, CloseResult, PicDir, PicPolicy, PicRouteState};
use std::collections::HashMap;
struct Directory(u64);
impl PicDir for Directory {
    fn holders_with_flags(&self, _: u64) -> HashMap<u64, bool> {
        (0..2)
            .filter(|w| self.0 & (1 << w) != 0)
            .map(|w| (w, false))
            .collect()
    }
}
#[no_mangle]
pub extern "C" fn state_new() -> *mut PicRouteState {
    Box::into_raw(Box::new(PicRouteState::new()))
}
#[no_mangle]
pub unsafe extern "C" fn assign(
    s: *mut PicRouteState,
    holders: u64,
    homes: u64,
    query: u64,
    out: *mut u64,
) {
    let s = &mut *s;
    let available: Vec<_> = (0..2).filter(|w| homes & (1 << w) != 0).collect();
    // Stable order among available workers reproduces the upstream locality permit rank.
    let a = assign_with_reservations_for_home(
        PicPolicy::TransferLocality,
        &[0],
        &[2048],
        &[0, 1],
        &Directory(holders),
        s,
        query as usize,
        Some(&available),
    );
    let vals = [
        a.home,
        a.per_seg_holder[0],
        a.home_reservation_id.unwrap(),
        a.source_reservation_ids[0].unwrap_or(0),
    ];
    std::ptr::copy_nonoverlapping(vals.as_ptr(), out, vals.len());
}
#[no_mangle]
pub unsafe extern "C" fn close_ids(s: *mut PicRouteState, a: u64, b: u64) {
    let s = &mut *s;
    for id in [a, b] {
        if id != 0 {
            assert_eq!(s.close_once(s.generation(), id), CloseResult::Applied);
        }
    }
}
#[no_mangle]
pub unsafe extern "C" fn state_end(s: *mut PicRouteState) {
    let s = Box::from_raw(s);
    assert_eq!((s.open_len(), s.load(0), s.load(1)), (0, 0, 0));
}
