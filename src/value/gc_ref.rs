//! GC reference handles. `externref` is real (a store-side host-payload arena);
//! the managed-GC refs (`anyref`/struct/array/exn) stay stubs until garbage collection lands.

use core::any::Any;
use core::marker::PhantomData;

use crate::canon::RefKind;
use crate::store::{
    decode_anyref_handle, AnyRefHandle, AsContext, AsContextMut, GcObject, ObjKind, StoreContext,
    StoreContextMut,
};
use crate::{Error, Result};

use super::gc_aggregate::{ArrayRef, StructRef};

/// Sentinel `generation` meaning "don't check": carried by internal references (cell decode,
/// table/global slots) that never dangle by the precise non-moving collection invariant. Only
/// host-created `Rooted`s captured via the GC API carry a real generation for the stale-handle
/// check (#27g).
const UNCHECKED_GENERATION: u32 = u32::MAX;
const UNCHECKED_STORE: u64 = 0;

/// A rooted handle to a GC value, keeping it alive within a [`RootScope`].
/// `Copy`, regardless of the referent type (mirrors `wasmtime::Rooted`).
pub struct Rooted<T> {
    index: u32,
    arena: RefKind,
    /// Store identity captured when this handle crosses the host boundary. Internal handles use
    /// [`UNCHECKED_STORE`] because their store provenance is guaranteed by the execution path.
    store: u64,
    /// GC-heap slot generation captured at creation (host GC handles), or
    /// [`UNCHECKED_GENERATION`]. A mismatch against the slot's current generation means the object
    /// was collected and the slot reused — a stale handle.
    generation: u32,
    _marker: PhantomData<T>,
}

impl<T> Clone for Rooted<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Rooted<T> {}

impl<T> Rooted<T> {
    /// Wraps a raw handle/index (an `anyref` handle for `AnyRef`, an arena index for
    /// `ExternRef`). Internal — the run loop builds reference values from raw handles. The handle is
    /// **unchecked** (no generation): internal references never dangle (precise non-moving GC).
    pub(crate) fn from_raw(index: u32, arena: RefKind) -> Self {
        Rooted {
            index,
            arena,
            store: UNCHECKED_STORE,
            generation: UNCHECKED_GENERATION,
            _marker: PhantomData,
        }
    }

    /// Wraps a raw handle with a captured GC-slot `generation` (a host GC handle the embedder may
    /// hold across a collection — the generation catches use after the object is collected).
    pub(crate) fn from_raw_gen(index: u32, generation: u32, store: u64, arena: RefKind) -> Self {
        Rooted {
            index,
            arena,
            store,
            generation,
            _marker: PhantomData,
        }
    }

    pub(crate) fn from_raw_store(index: u32, store: u64, arena: RefKind) -> Self {
        Rooted {
            index,
            arena,
            store,
            generation: UNCHECKED_GENERATION,
            _marker: PhantomData,
        }
    }

    /// The raw handle/index behind this rooted reference.
    pub(crate) fn raw(self) -> u32 {
        self.index
    }

    pub(crate) fn check_store(self, inner: &crate::store::StoreInner) {
        inner.check_handle(self.store);
    }

    pub(crate) fn belongs_to_store(self, inner: &crate::store::StoreInner) -> bool {
        self.store == UNCHECKED_STORE || self.store == inner.store_id()
    }

    /// Reinterprets a rooted handle without losing its stale-handle generation.
    pub(crate) fn cast<U>(self) -> Rooted<U> {
        Rooted {
            index: self.index,
            arena: self.arena,
            store: self.store,
            generation: self.generation,
            _marker: PhantomData,
        }
    }

    /// Resolves this handle to a live GC-heap slot, faulting if a captured generation no longer
    /// matches the slot's — the object was collected and its slot reused, so this host handle is
    /// stale (#27g). Internal/`UNCHECKED` handles skip the generation check.
    pub(crate) fn gc_slot_checked(self, inner: &crate::store::StoreInner) -> Result<u32> {
        inner.check_handle(self.store);
        let slot = gc_slot(inner, self.index)?;
        if self.generation != UNCHECKED_GENERATION
            && inner.gc.generation(slot) != Some(self.generation)
        {
            return Err(Error::msg("stale gc reference (object was collected)"));
        }
        Ok(slot)
    }

    /// Validates a captured generation against an arena slot's `current_generation`, returning the
    /// slot index. Internal/`UNCHECKED` handles skip the check; a mismatch (or a missing slot, i.e.
    /// `None`) means the referent was collected and its slot possibly reused — a stale handle. Used
    /// by the reclaimable `externref`/`exn` arenas (the GC heap uses [`gc_slot_checked`](Self::gc_slot_checked)).
    pub(crate) fn checked(
        self,
        current_generation: Option<u32>,
        inner: &crate::store::StoreInner,
    ) -> Result<u32> {
        inner.check_handle(self.store);
        let Some(current_generation) = current_generation else {
            return Err(Error::msg("stale reference (object was collected)"));
        };
        if self.generation != UNCHECKED_GENERATION && current_generation != self.generation {
            return Err(Error::msg("stale reference (object was collected)"));
        }
        Ok(self.index)
    }

    /// Whether `a` and `b` refer to the same GC object (reference identity). Under the grow-only
    /// arena each live object has a unique handle, so this is handle equality. An associated
    /// function (not a method), matching `wasmtime::Rooted::ref_eq`'s `(store, a, b)` shape.
    pub fn ref_eq<U>(store: impl AsContext, a: &Rooted<T>, b: &Rooted<U>) -> Result<bool> {
        let ctx = store.as_context();
        ctx.inner().check_handle(a.store);
        ctx.inner().check_handle(b.store);
        a.validate_liveness(ctx.inner())?;
        b.validate_liveness(ctx.inner())?;
        Ok(a.arena == b.arena
            && a.index == b.index
            && (a.generation == UNCHECKED_GENERATION
                || b.generation == UNCHECKED_GENERATION
                || a.generation == b.generation))
    }

    fn validate_liveness(self, inner: &crate::store::StoreInner) -> Result<()> {
        match self.arena {
            RefKind::Any => {
                if matches!(decode_anyref_handle(self.index), AnyRefHandle::Slot(_)) {
                    self.gc_slot_checked(inner)?;
                }
            }
            RefKind::Extern => {
                let _ = inner.externref_checked(self.cast::<ExternRef>())?;
            }
            RefKind::Exn => {
                let _ = inner.exn_checked(self.cast::<ExnRef>())?;
            }
            RefKind::Func => {
                return Err(Error::msg("invalid rooted reference arena"));
            }
        }
        Ok(())
    }
}

impl<T> core::fmt::Debug for Rooted<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Rooted").finish_non_exhaustive()
    }
}

/// A scope bounding the lifetime of [`Rooted`] references. It delegates store access to the wrapped
/// store, so it's usable anywhere an `AsContext[Mut]` is. On drop it unwinds the host roots
/// registered within it (back to the high-water mark recorded at `new`), so objects rooted only by
/// this scope become collectable again (#27g).
pub struct RootScope<S: AsContextMut> {
    store: S,
    /// Host-root high-water mark captured at construction; restored on drop.
    mark: usize,
}

impl<S: AsContextMut> RootScope<S> {
    pub fn new(mut store: S) -> Self {
        let mark = store.as_context_mut().inner_mut().gc_roots_mark();
        RootScope { store, mark }
    }
}

impl<S: AsContextMut> Drop for RootScope<S> {
    fn drop(&mut self) {
        self.store
            .as_context_mut()
            .inner_mut()
            .gc_roots_truncate(self.mark);
    }
}

impl<T: 'static> RootScope<&mut crate::func::Caller<'_, T>> {
    /// Reborrows the wrapped [`Caller`](crate::Caller) for operations inside this scope without
    /// exposing `&mut S` (which would allow swapping stores and breaking LIFO root unwinding).
    pub fn caller(&mut self) -> crate::func::Caller<'_, T> {
        self.store.reborrow()
    }
}

impl<S: AsContextMut> AsContext for RootScope<S> {
    type Data = S::Data;

    fn as_context(&self) -> StoreContext<'_, S::Data> {
        self.store.as_context()
    }
}

impl<S: AsContextMut> AsContextMut for RootScope<S> {
    fn as_context_mut(&mut self) -> StoreContextMut<'_, S::Data> {
        self.store.as_context_mut()
    }
}

impl<S: AsContextMut> core::fmt::Debug for RootScope<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RootScope").finish_non_exhaustive()
    }
}

/// An opaque host reference (`externref`).
#[derive(Debug)]
pub struct ExternRef {
    _private: (),
}

impl ExternRef {
    /// Wraps a host `value` as an `externref`, stored in the store's externref arena.
    pub fn new<T>(mut store: impl AsContextMut, value: T) -> Result<Rooted<ExternRef>>
    where
        T: Any + Send + Sync + 'static,
    {
        let mut ctx = store.as_context_mut();
        // Reserve through the limiter + charge the GC budget (the arena is reclaimable now, #27g).
        let index = ctx.store_mut().gc_alloc_externref(Box::new(value))?;
        let inner = ctx.inner_mut();
        // Register as a host root so a guest collection across this handle keeps it alive.
        inner.push_gc_root(index, crate::canon::RefKind::Extern);
        // Stamp the slot generation so a handle held past a reclaiming collection faults (vs. a
        // reused slot). `RootScope`/`push_gc_root` keeps it live until the scope drops.
        Ok(Rooted::from_raw_gen(
            index,
            inner.externref_generation(index),
            inner.store_id(),
            RefKind::Extern,
        ))
    }
}

impl Rooted<ExternRef> {
    /// Borrows the host payload behind this `externref` (downcast with `Any`). `None` if
    /// the referent carries no host data. Mirrors `wasmtime::ExternRef::data` (reached
    /// there via `Rooted`'s `Deref`; we expose it directly to stay `unsafe`-free).
    pub fn data<'a, T>(
        &self,
        store: impl Into<StoreContext<'a, T>>,
    ) -> Result<Option<&'a (dyn Any + Send + Sync)>>
    where
        T: 'static,
    {
        store.into().inner().externref_checked(*self)
    }

    /// Mutably borrows the host payload behind this `externref`. Mirrors
    /// `wasmtime::ExternRef::data_mut`.
    pub fn data_mut<'a, T>(
        &self,
        store: impl Into<StoreContextMut<'a, T>>,
    ) -> Result<Option<&'a mut (dyn Any + Send + Sync)>>
    where
        T: 'static,
    {
        store.into().into_inner_mut().externref_checked_mut(*self)
    }
}

/// A managed GC reference under the `any` hierarchy (`anyref`). The handle lives in the wrapping
/// [`Rooted`]; the inspection/cast methods are on `Rooted<AnyRef>` (the `Rooted<ExternRef>::data`
/// pattern — keeps us `unsafe`-free, and `rooted.method()` still matches wasmtime call sites).
#[derive(Debug)]
pub struct AnyRef {
    _private: (),
}

impl Rooted<AnyRef> {
    /// Reinterprets this `anyref` as a `structref`, erroring if it isn't one.
    pub fn unwrap_struct(&self, store: impl AsContext) -> Result<Rooted<StructRef>> {
        self.as_struct(store)?
            .ok_or_else(|| Error::msg("anyref is not a struct"))
    }

    /// This `anyref` as a `structref` if it is one, else `None`.
    pub fn as_struct(&self, store: impl AsContext) -> Result<Option<Rooted<StructRef>>> {
        let ctx = store.as_context();
        Ok(if obj_kind(ctx.inner(), *self)? == Some(ObjKind::Struct) {
            Some(self.cast())
        } else {
            None
        })
    }

    /// Reinterprets this `anyref` as an `arrayref`, erroring if it isn't one.
    pub fn unwrap_array(&self, store: impl AsContext) -> Result<Rooted<ArrayRef>> {
        self.as_array(store)?
            .ok_or_else(|| Error::msg("anyref is not an array"))
    }

    /// This `anyref` as an `arrayref` if it is one, else `None`.
    pub fn as_array(&self, store: impl AsContext) -> Result<Option<Rooted<ArrayRef>>> {
        let ctx = store.as_context();
        Ok(if obj_kind(ctx.inner(), *self)? == Some(ObjKind::Array) {
            Some(self.cast())
        } else {
            None
        })
    }
}

/// An exception reference (`exnref`).
#[derive(Debug)]
pub struct ExnRef {
    _private: (),
}

/// Decodes an `anyref` handle to a heap slot, erroring on an `i31` (which isn't a heap object).
pub(super) fn gc_slot(inner: &crate::store::StoreInner, handle: u32) -> Result<u32> {
    match decode_anyref_handle(handle) {
        AnyRefHandle::Slot(i) => Ok(i),
        AnyRefHandle::I31(_) => Err(Error::msg("reference is an i31, not a heap object")),
    }
    .and_then(|i| {
        gc_object(inner, i)?;
        Ok(i)
    })
}

/// The object at a heap slot, erroring if the handle dangles.
pub(super) fn gc_object(inner: &crate::store::StoreInner, slot: u32) -> Result<&GcObject> {
    inner
        .gc_object(slot)
        .ok_or_else(|| Error::msg("dangling gc reference"))
}

/// The `ObjKind` of the object an `anyref` handle points at (`None` for an `i31`).
fn obj_kind(inner: &crate::store::StoreInner, handle: Rooted<AnyRef>) -> Result<Option<ObjKind>> {
    match decode_anyref_handle(handle.raw()) {
        AnyRefHandle::I31(_) => Ok(None),
        AnyRefHandle::Slot(_) => {
            let slot = handle.gc_slot_checked(inner)?;
            Ok(Some(gc_object(inner, slot)?.header.kind))
        }
    }
}
