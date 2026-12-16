//! Run coverage for VRAM bound as PCI P2PDMA pages (`NV_RS_UVM_P2PMEM_BIND`,
//! `docs/VRAM_P2PMEM.md`). nvidia_rs extension with no stock-580 counterpart.
//!
//! A GPU's P2PDMA runs are BAR1 ranges registered with `pci_p2pdma_add_resource()`. Linux 6.8
//! cannot remove one before the driver unbinds, so runs only grow and a later bind reuses them.
//! [`plan`] works out which parts of a dma-buf's extents (BAR1 offsets, which on GSP-RM GPUs are
//! FB offsets: BAR1 maps VRAM 1:1) no run covers yet, as the new runs to register, within the
//! per-GPU cap. [`pin_ok`] decides whether a dma-buf pin's memory may be bound at all, and
//! [`overlaps_any`] refuses a bind over frames another live binding already maps.

use crate::rmapi::memory::{is_turing_compressible_kind, Backing};

/// Alignment and size granule of every run and extent: the x86-64 `SPARSEMEM_VMEMMAP`
/// subsection `memremap_pages()` needs.
pub const GRANULE: u64 = 2 << 20;

/// The run's pool allocation failed (another holder took pages of it): the frames under it stay
/// held forever and no bind may use it.
pub const RUN_POISONED: u32 = 1;

/// One BAR1 range: a registered run, a dma-buf extent, or a run to register. Mirrors
/// `struct nv_rs_p2pmem_range` in `kernel-open/nvidia/p2pmem.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Range {
    pub offset: u64,
    pub len: u64,
    /// [`RUN_POISONED`] on a registered run; 0 elsewhere.
    pub flags: u32,
    pub reserved: u32,
}

impl Range {
    pub const fn new(offset: u64, len: u64) -> Self {
        Self {
            offset,
            len,
            flags: 0,
            reserved: 0,
        }
    }

    /// One past the last byte; `None` when that does not fit in a `u64`.
    pub const fn end(&self) -> Option<u64> {
        self.offset.checked_add(self.len)
    }

    /// Non-empty, granule-aligned in offset and length, and not wrapping.
    pub const fn is_granular(&self) -> bool {
        self.len != 0
            && self.offset.is_multiple_of(GRANULE)
            && self.len.is_multiple_of(GRANULE)
            && self.end().is_some()
    }

    const fn contains(&self, at: u64) -> bool {
        match self.end() {
            Some(end) => self.offset <= at && at < end,
            None => false,
        }
    }

    const fn overlaps(&self, other: &Range) -> bool {
        match (self.end(), other.end()) {
            (Some(a), Some(b)) => self.offset < b && other.offset < a,
            _ => false,
        }
    }
}

/// Why a bind cannot be planned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanError {
    /// An extent is empty, not 2 MiB aligned in offset or size, or wraps.
    Unaligned,
    /// An extent overlaps a poisoned run.
    Busy,
    /// The new runs would take the GPU past its cap.
    Cap,
    /// More new runs than the caller has room for.
    TooMany,
}

impl PlanError {
    /// The `-errno` the bind ioctl returns.
    pub const fn errno(self) -> i32 {
        match self {
            Self::Unaligned => -22,           // -EINVAL
            Self::Busy => -16,                // -EBUSY
            Self::Cap | Self::TooMany => -28, // -ENOSPC
        }
    }
}

/// What [`plan`] wrote: `count` new runs in `out`, `added` bytes in all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub count: usize,
    pub added: u64,
}

/// The first range of `set` that contains `at`.
fn covering(set: &[Range], at: u64) -> Option<&Range> {
    set.iter().find(|r| r.contains(at))
}

/// The lowest start in `set` above `at`.
fn next_start(set: &[Range], at: u64) -> Option<u64> {
    set.iter()
        .map(|r| r.offset)
        .filter(|&start| start > at)
        .min()
}

/// The new runs that cover every byte of `extents` no run of `runs` covers yet, written to `out`
/// in the order they are met. Adjacent new pieces merge into one run. `registered` is the bytes
/// `runs` already hold and `cap` the most the GPU may hold. `runs` must not overlap one another;
/// extents may overlap one another and come in any order. Nothing is planned on error.
pub fn plan(
    runs: &[Range],
    extents: &[Range],
    registered: u64,
    cap: u64,
    out: &mut [Range],
) -> Result<Plan, PlanError> {
    if extents.iter().any(|e| !e.is_granular()) {
        return Err(PlanError::Unaligned);
    }
    if extents.iter().any(|e| {
        runs.iter()
            .any(|r| r.flags & RUN_POISONED != 0 && r.overlaps(e))
    }) {
        return Err(PlanError::Busy);
    }
    let mut count = 0usize;
    let mut added = 0u64;
    for ext in extents {
        // is_granular() checked the end fits
        let end = ext.end().ok_or(PlanError::Unaligned)?;
        let mut cursor = ext.offset;
        while cursor < end {
            let planned = &out[..count];
            if let Some(r) = covering(runs, cursor).or_else(|| covering(planned, cursor)) {
                cursor = r.end().ok_or(PlanError::Unaligned)?.min(end);
                continue;
            }
            let gap_end = [next_start(runs, cursor), next_start(planned, cursor)]
                .into_iter()
                .flatten()
                .fold(end, u64::min);
            let len = gap_end - cursor;
            added = added.checked_add(len).ok_or(PlanError::Cap)?;
            if registered
                .checked_add(added)
                .is_none_or(|total| total > cap)
            {
                return Err(PlanError::Cap);
            }
            match count.checked_sub(1).map(|i| &mut out[i]) {
                Some(last) if last.end() == Some(cursor) => last.len += len,
                _ => {
                    let slot = out.get_mut(count).ok_or(PlanError::TooMany)?;
                    *slot = Range::new(cursor, len);
                    count += 1;
                }
            }
            cursor = gap_end;
        }
    }
    Ok(Plan { count, added })
}

/// Why the memory behind a dma-buf pin may not be bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PinError {
    /// No export pin holds the backing (or it is not video memory).
    NotPinned,
    /// The pinned backing has a compressible PTE kind: the BAR1 identity PTEs are kind 0, so a
    /// peer would DMA raw compressed bytes.
    Compressible,
    /// BAR1 does not map the range 1:1.
    NotMapped,
}

impl PinError {
    /// The `-errno` the bind ioctl returns.
    pub const fn errno(self) -> i32 {
        match self {
            Self::NotPinned | Self::Compressible => -22, // -EINVAL
            Self::NotMapped => -19,                      // -ENODEV
        }
    }
}

/// Whether one dma-buf pin may be bound as P2PDMA pages. `pinned` is the backing the export pin
/// table recorded for it (`None` once the pin is gone), and `bar1_maps` whether BAR1 maps VRAM
/// 1:1 up to the end of the dma-buf's highest extent.
pub const fn pin_ok(pinned: Option<Backing>, bar1_maps: bool) -> Result<(), PinError> {
    let Some(Backing::Video { pte_kind, .. }) = pinned else {
        return Err(PinError::NotPinned);
    };
    if is_turing_compressible_kind(pte_kind) {
        return Err(PinError::Compressible);
    }
    if !bar1_maps {
        return Err(PinError::NotMapped);
    }
    Ok(())
}

/// Whether any range of `a` overlaps any range of `b` (a wrapping range overlaps nothing).
pub fn overlaps_any(a: &[Range], b: &[Range]) -> bool {
    a.iter().any(|x| b.iter().any(|y| x.overlaps(y)))
}

#[cfg(test)]
#[path = "p2pmem_tests.rs"]
mod tests;
