//! A separate test binary injects large-allocation failures without changing production APIs.
use graph_storage::{GridBuildError, GridGraph, Square4};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct RejectLarge;
// SAFETY: all accepted allocations and all deallocations retain System's layout contract.
unsafe impl GlobalAlloc for RejectLarge {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= 1_000_000 {
            std::ptr::null_mut()
        } else {
            unsafe { System.alloc(layout) }
        }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}
#[global_allocator]
static ALLOCATOR: RejectLarge = RejectLarge;

#[test]
fn either_buffer_reservation_failure_precedes_all_initializers() {
    let called = Cell::new(false);
    let first = GridGraph::<u8, u64, Square4>::from_fn(
        1024,
        1024,
        |_| {
            called.set(true);
            0
        },
        |_| {
            called.set(true);
            0
        },
    );
    assert!(matches!(first, Err(GridBuildError::AllocationFailed(_))));
    assert!(!called.get());
    // ZST tile blocks reserve without an allocation; the edge buffer must fail next.
    let second = GridGraph::<(), u64, Square4>::from_fn(
        1024,
        1024,
        |_| {
            called.set(true);
            ()
        },
        |_| {
            called.set(true);
            0
        },
    );
    assert!(matches!(second, Err(GridBuildError::AllocationFailed(_))));
    assert!(!called.get());
}
