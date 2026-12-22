//! Run-loop side of garbage collection (#27g): recover the live operand/local roots, trigger a
//! collection, and the **reservation flow** that keeps guest GC allocation within a limiter-granted
//! byte budget.
//!
//! The reservation check runs *before* an allocating op pops its operands, so a collection it
//! triggers still sees those operands (the object's field values) as roots — and so a suspend to
//! grow the reservation can simply re-execute the op. Growing the reservation needs the
//! (`T`-generic) limiter, so it suspends to the driver (`Outcome::GcGrow`), exactly like
//! `memory.grow`.

// Segment indexing is into the wasmparser-validated data/elem index space (#33 carve-out).
#![allow(clippy::indexing_slicing)]

use super::{Execution, StepOutcome};
use crate::error::ir_get;
use crate::instance::Instance;
use crate::module::op::Op;
use crate::store::StoreInner;
use crate::trap::Trap;
use crate::Result;

impl Execution {
    /// Runs a mark-sweep collection seeded with this execution's live operand/local roots. A safe
    /// point: operands are recovered from the root shadow, so live references survive.
    pub(super) fn gc_collect_now(&mut self, inner: &mut StoreInner) -> Result<()> {
        let roots = self.operand_roots()?;
        inner.gc_collect(&roots)
    }

    /// Ensures the GC reservation covers a `charge`-byte allocation. Called with operands still on
    /// the stack. `None` ⇒ place the object now; `Some(out)` ⇒ suspend `out` so the driver grows the
    /// reservation through the limiter, then re-executes this op. An object too large for the bound
    /// (the limiter, or the abort cap when none is installed) traps later in `grow_gc_reservation` —
    /// `gc_reserve` itself never errors.
    ///
    /// **Collect-then-grow only for real pressure.** Growth *within* the pre-authorized
    /// `gc_heap_reservation` is granted directly — no limiter, no collection — since the embedder
    /// authorized that much; a store that stays within its budget never collects, it just drops.
    /// Only growth *beyond* the budget is real memory pressure, and there we collect first (reclaim
    /// before committing more) and grow through the limiter if the collection didn't free enough.
    pub(super) fn gc_reserve(
        &mut self,
        inner: &mut StoreInner,
        charge: usize,
        ip: u32,
    ) -> Result<Option<StepOutcome>> {
        if inner.gc.fits(charge) {
            return Ok(None);
        }
        let mut collected = false;
        // Only collect when there are live bytes and the growth exceeds the free budget.
        if inner.gc.byte_size() > 0
            && !inner.gc.is_free_grant(inner.gc.desired_reservation(charge))
            && inner.gc.is_collecting()
        {
            self.gc_collect_now(inner)?;
            collected = true;
            if inner.gc.fits(charge) && !inner.gc.should_grow_after_collect() {
                return Ok(None);
            }
        }
        if collected && inner.gc.fits(charge) {
            let reserved_target = inner.gc.desired_growth_target(charge);
            if reserved_target <= inner.gc.reserved() {
                return Ok(None);
            }
            return Ok(Some(StepOutcome::GcGrow {
                reserved_target,
                bytes_needed: charge as u64,
                opportunistic: true,
                return_ip: ip,
            }));
        }
        // Recompute after a possible collection (which may have lowered `used`, hence the target).
        let reserved_target = inner.gc.desired_reservation(charge);
        if inner.gc.is_free_grant(reserved_target) {
            let granted = inner.gc.grant(reserved_target);
            inner.engine().add_gc_committed(granted);
            return Ok(None);
        }
        Ok(Some(StepOutcome::GcGrow {
            reserved_target,
            bytes_needed: charge as u64,
            opportunistic: false,
            return_ip: ip,
        }))
    }

    /// The GC-heap byte charge of an allocating op (`None` for a non-allocating op), computed
    /// *without* popping — array element counts are peeked off the top of the operand stack, which
    /// re-execution after a reservation grow leaves untouched.
    pub(super) fn gc_alloc_charge(
        &self,
        inner: &StoreInner,
        instance: Instance,
        op: &Op,
    ) -> Result<Option<usize>> {
        let module = inner.instance(instance).module.clone();
        let data_len = match op {
            Op::StructNew(ty, _) | Op::StructNewDefault(ty, _) => {
                module.inner().struct_layout(*ty)?.size()
            }
            Op::ArrayNew(ty, _) | Op::ArrayNewDefault(ty, _) => {
                let stride = module.inner().array_layout(*ty)?.stride();
                array_bytes(self.peek_count()?, stride)?
            }
            Op::ArrayNewFixed { ty, n, .. } => {
                module.inner().array_layout(*ty)?.body_size(*n as usize)
            }
            Op::ArrayNewData { ty, data, .. } => {
                let stride = module.inner().array_layout(*ty)?.stride();
                let dropped = *ir_get(&inner.instance(instance).dropped_data, *data)?;
                let seg = if dropped {
                    0
                } else {
                    ir_get(&module.inner().datas, *data)?.bytes.len()
                };
                seg_clamped_charge(self.peek_count()?, stride, seg)
            }
            Op::ArrayNewElem { ty, elem, .. } => {
                let stride = module.inner().array_layout(*ty)?.stride();
                let seg = ir_get(&inner.instance(instance).elems, *elem)?
                    .len()
                    .saturating_mul(stride);
                seg_clamped_charge(self.peek_count()?, stride, seg)
            }
            _ => return Ok(None),
        };
        Ok(Some(inner.gc_object_charge(data_len)))
    }

    /// The top operand read as an unsigned element count (the array length on `array.new*`).
    fn peek_count(&self) -> Result<usize> {
        Ok(self.top_i32()? as u32 as usize)
    }
}

/// `count * stride`, trapping (not overflowing) on a hostile element count.
fn array_bytes(count: usize, stride: usize) -> Result<usize> {
    count
        .checked_mul(stride)
        .ok_or_else(|| Trap::AllocationTooLarge.into())
}

/// The reservation charge for `array.new_data`/`array.new_elem`: the count-based body size clamped to
/// the source segment's byte length. The clamp stops a hostile (soon-to-be-out-of-bounds or
/// overflowing) count from over-reserving — the op then re-runs and traps with the correct
/// out-of-bounds / too-large error from its own handler, while the reservation only ever grew by a
/// bounded, segment-sized amount. A legitimate in-bounds count charges its exact body size.
fn seg_clamped_charge(count: usize, stride: usize, seg_bytes: usize) -> usize {
    count
        .checked_mul(stride)
        .map_or(seg_bytes, |v| v.min(seg_bytes))
}
