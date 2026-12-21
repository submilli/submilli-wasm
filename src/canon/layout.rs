//! Byte-layout of a GC aggregate type, computed once per type from the module IR. A GC object's
//! body is a single tightly-packed `Box<[u8]>`; the field/element *types* live here (encoded
//! once per type), not per element. Scalars occupy their natural width; references occupy a
//! 4-byte handle. The interpreter reads/writes the body through these slots (see `store::gc`).

use std::sync::Arc;

use super::keys::{CBody, CField, CHeap, CStore, CVal, CanonRef};
use super::{AggKind, CanonicalTypeId, CompositeBody, IrField, IrHeap, IrStorage, IrVal};

/// Width of a reference handle in a packed GC body (a `u32` slot/i31/arena handle).
pub(crate) const REF_WIDTH: usize = 4;

/// A scalar field/element storage kind and its byte width.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum ScalarKind {
    I8,
    I16,
    I32,
    I64,
    F32,
    F64,
    V128,
}

impl ScalarKind {
    pub(crate) fn width(self) -> usize {
        match self {
            ScalarKind::I8 => 1,
            ScalarKind::I16 => 2,
            ScalarKind::I32 | ScalarKind::F32 => 4,
            ScalarKind::I64 | ScalarKind::F64 => 8,
            ScalarKind::V128 => 16,
        }
    }

    /// Whether this is a packed sub-`i32` integer (`i8`/`i16`), read via `*.get_s`/`get_u`.
    pub(crate) fn is_packed(self) -> bool {
        matches!(self, ScalarKind::I8 | ScalarKind::I16)
    }
}

/// Which reference hierarchy a ref field/element belongs to — selects the `Val` variant the
/// stored handle materializes into. Mirrors `Val::null_for_heap`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum RefKind {
    Func,
    Extern,
    Any,
    Exn,
}

/// One field (struct) or the element (array): a typed slot at a byte offset within the body.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Slot {
    Scalar { offset: usize, kind: ScalarKind },
    Ref { offset: usize, kind: RefKind },
}

impl Slot {
    pub(crate) fn offset(self) -> usize {
        match self {
            Slot::Scalar { offset, .. } | Slot::Ref { offset, .. } => offset,
        }
    }

    pub(crate) fn width(self) -> usize {
        match self {
            Slot::Scalar { kind, .. } => kind.width(),
            Slot::Ref { .. } => REF_WIDTH,
        }
    }
}

/// Handle-free heap-type expectation stored on [`TypeInfo`] for lock-free host validation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum HeapCheck {
    Func,
    NoFunc,
    Extern,
    NoExtern,
    Any,
    Eq,
    I31,
    Struct,
    Array,
    Exn,
    NoExn,
    None,
    Concrete(AggKind, CanonicalTypeId),
}

/// Handle-free storage expectation for a struct field or array element.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum StorageCheck {
    I8,
    I16,
    I32,
    I64,
    F32,
    F64,
    V128,
    Ref { nullable: bool, heap: HeapCheck },
}

/// Precomputed metadata for one struct field or array element.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct FieldMeta {
    pub(crate) slot: Slot,
    pub(crate) mutable: bool,
    pub(crate) check: StorageCheck,
}

/// Immutable per-type runtime metadata computed once at interning and cached per `Store`, so
/// hot-path GC/host operations never contend on the shared `Engine::types` `RwLock`.
#[derive(Clone, Debug)]
pub(crate) struct TypeInfo {
    pub(crate) kind: TypeInfoKind,
    /// Strict declared supertypes `[parent, grandparent, ...]` of this canonical type.
    supertypes: Arc<[CanonicalTypeId]>,
}

/// Per-kind payload inside [`TypeInfo`].
#[derive(Clone, Debug)]
pub(crate) enum TypeInfoKind {
    Func,
    Struct {
        layout: Arc<StructLayout>,
        fields: Arc<[FieldMeta]>,
        trace: TracePlan,
    },
    Array {
        layout: ArrayLayout,
        field: FieldMeta,
        trace: TracePlan,
    },
}

impl TypeInfo {
    pub(super) fn from_cbody(body: &CBody, supertypes: Arc<[CanonicalTypeId]>) -> Self {
        let kind = match body {
            CBody::Func(..) => TypeInfoKind::Func,
            CBody::Struct(cfields) => {
                let layout =
                    StructLayout::of(cfields.iter().map(|f| |offset| cfield_slot(f, offset)));
                let fields: Arc<[FieldMeta]> = cfields
                    .iter()
                    .zip(layout.fields().iter().copied())
                    .map(|(f, slot)| FieldMeta {
                        slot,
                        mutable: f.mutable,
                        check: cfield_check(f),
                    })
                    .collect();
                let trace = TracePlan::from_struct(&layout);
                TypeInfoKind::Struct {
                    layout: Arc::new(layout),
                    fields,
                    trace,
                }
            }
            CBody::Array(f) => {
                let slot = cfield_slot(f, 0);
                let layout = ArrayLayout::of(slot);
                let field = FieldMeta {
                    slot,
                    mutable: f.mutable,
                    check: cfield_check(f),
                };
                let trace = TracePlan::from_array(layout);
                TypeInfoKind::Array {
                    layout,
                    field,
                    trace,
                }
            }
        };
        TypeInfo { kind, supertypes }
    }

    pub(crate) fn trace_plan(&self) -> TracePlan {
        match &self.kind {
            TypeInfoKind::Func => TracePlan::Func,
            TypeInfoKind::Struct { trace, .. } | TypeInfoKind::Array { trace, .. } => trace.clone(),
        }
    }

    /// Whether `target` is a strict declared supertype of this canonical type.
    pub(crate) fn has_supertype(&self, target: CanonicalTypeId) -> bool {
        self.supertypes.contains(&target)
    }
}

/// Precomputed GC trace plan for a canonical type, built once at interning so tracing skips
/// scalar arrays in O(1), never materializes public handles, and never allocates.
#[derive(Clone, Debug)]
pub(crate) enum TracePlan {
    Func,
    Struct {
        /// Total packed byte size of the struct body.
        size: usize,
        /// GC-traced reference fields (`Any`/`Extern`/`Exn`), excluding `Func` (store-lifetime).
        refs: Arc<[(usize, RefKind)]>,
    },
    Array {
        stride: usize,
        /// `Some(kind)` for arrays of GC-traced references (`Any`/`Extern`/`Exn`); `None` for
        /// scalars and `funcref` arrays (no element loop needed during collection).
        elem_ref: Option<RefKind>,
    },
}

impl TracePlan {
    fn from_struct(s: &StructLayout) -> Self {
        let refs: Arc<[(usize, RefKind)]> = s
            .fields()
            .iter()
            .filter_map(|&slot| match slot {
                Slot::Ref { offset, kind } if kind != RefKind::Func => Some((offset, kind)),
                _ => None,
            })
            .collect();
        TracePlan::Struct {
            size: s.size(),
            refs,
        }
    }

    fn from_array(a: ArrayLayout) -> Self {
        TracePlan::Array {
            stride: a.stride(),
            elem_ref: match a.elem_at(0) {
                Slot::Ref { kind, .. } if kind != RefKind::Func => Some(kind),
                _ => None,
            },
        }
    }
}

/// The packed byte layout of a struct or array type.
#[derive(Clone, Debug)]
pub(crate) enum Layout {
    Struct(StructLayout),
    Array(ArrayLayout),
}

/// The packed byte layout of a struct type: each field at a precomputed offset; `size` is the
/// total body length.
#[derive(Clone, Debug)]
pub(crate) struct StructLayout {
    fields: Box<[Slot]>,
    size: usize,
}

/// The packed byte layout of an array type: a homogeneous element repeated. `stride` is the
/// element width (`elem` carries a dummy offset 0 — each element `k` lives at `k * stride`).
#[derive(Copy, Clone, Debug)]
pub(crate) struct ArrayLayout {
    elem: Slot,
    stride: usize,
}

impl Layout {
    /// Builds the layout for an aggregate body (returns `None` for function types, which are
    /// never heap-allocated).
    pub(crate) fn from_body(body: &CompositeBody) -> Option<Layout> {
        match body {
            CompositeBody::Func { .. } => None,
            CompositeBody::Struct(fields) => Some(Layout::Struct(StructLayout::of(
                fields.iter().map(|f| |offset| field_slot(f, offset)),
            ))),
            CompositeBody::Array(f) => Some(Layout::Array(ArrayLayout::of(field_slot(f, 0)))),
        }
    }

    /// The struct layout, or `None` for an array.
    pub(crate) fn as_struct(&self) -> Option<&StructLayout> {
        match self {
            Layout::Struct(layout) => Some(layout),
            Layout::Array(_) => None,
        }
    }

    /// The array layout, or `None` for a struct.
    pub(crate) fn as_array(&self) -> Option<ArrayLayout> {
        match self {
            Layout::Array(layout) => Some(*layout),
            Layout::Struct(_) => None,
        }
    }
}

impl StructLayout {
    /// Lays the fields out back to back; each item builds its slot at the offset it is given.
    fn of<F: FnOnce(usize) -> Slot>(slot_at: impl Iterator<Item = F>) -> StructLayout {
        let mut size = 0;
        let fields = slot_at
            .map(|slot_at| {
                let slot = slot_at(size);
                size += slot.width();
                slot
            })
            .collect();
        StructLayout { fields, size }
    }

    pub(crate) fn fields(&self) -> &[Slot] {
        &self.fields
    }

    /// The slot of field `i`, or `None` if out of range.
    pub(crate) fn field(&self, i: usize) -> Option<Slot> {
        self.fields.get(i).copied()
    }

    /// Total byte size of a struct body.
    pub(crate) fn size(&self) -> usize {
        self.size
    }
}

impl ArrayLayout {
    fn of(elem: Slot) -> ArrayLayout {
        ArrayLayout {
            elem,
            stride: elem.width(),
        }
    }

    /// The element slot at index `i` (offset = `i * stride`).
    pub(crate) fn elem_at(self, i: usize) -> Slot {
        with_offset(self.elem, i * self.stride)
    }

    pub(crate) fn stride(self) -> usize {
        self.stride
    }

    /// Total byte size of a body holding `len` elements.
    pub(crate) fn body_size(self, len: usize) -> usize {
        len * self.stride
    }

    /// Whether this array's element storage matches a packed host-slice type (`I8`, `I16`, `I64`).
    pub(crate) fn matches_packed_storage(self, expected: &crate::value::StorageType) -> bool {
        use crate::value::{StorageType, ValType};
        matches!(
            (self.elem, expected),
            (
                Slot::Scalar {
                    kind: ScalarKind::I8,
                    ..
                },
                StorageType::I8,
            ) | (
                Slot::Scalar {
                    kind: ScalarKind::I16,
                    ..
                },
                StorageType::I16,
            ) | (
                Slot::Scalar {
                    kind: ScalarKind::I64,
                    ..
                },
                StorageType::ValType(ValType::I64),
            )
        )
    }
}

fn field_slot(f: &IrField, offset: usize) -> Slot {
    match &f.storage {
        IrStorage::I8 => Slot::Scalar {
            offset,
            kind: ScalarKind::I8,
        },
        IrStorage::I16 => Slot::Scalar {
            offset,
            kind: ScalarKind::I16,
        },
        IrStorage::Val(v) => val_slot(v, offset),
    }
}

fn val_slot(v: &IrVal, offset: usize) -> Slot {
    let kind = match v {
        IrVal::I32 => ScalarKind::I32,
        IrVal::I64 => ScalarKind::I64,
        IrVal::F32 => ScalarKind::F32,
        IrVal::F64 => ScalarKind::F64,
        IrVal::V128 => ScalarKind::V128,
        IrVal::Ref { heap, .. } => {
            return Slot::Ref {
                offset,
                kind: ref_kind(heap),
            }
        }
    };
    Slot::Scalar { offset, kind }
}

/// The reference hierarchy of a heap type (mirrors `Val::null_for_heap`).
fn ref_kind(heap: &IrHeap) -> RefKind {
    use super::AggKind;
    match heap {
        IrHeap::Func | IrHeap::NoFunc | IrHeap::Concrete(_, AggKind::Func) => RefKind::Func,
        IrHeap::Extern | IrHeap::NoExtern => RefKind::Extern,
        IrHeap::Exn | IrHeap::NoExn => RefKind::Exn,
        _ => RefKind::Any,
    }
}

fn with_offset(slot: Slot, offset: usize) -> Slot {
    match slot {
        Slot::Scalar { kind, .. } => Slot::Scalar { offset, kind },
        Slot::Ref { kind, .. } => Slot::Ref { offset, kind },
    }
}

fn cfield_slot(f: &CField, offset: usize) -> Slot {
    match &f.storage {
        CStore::Packed(0) => Slot::Scalar {
            offset,
            kind: ScalarKind::I8,
        },
        CStore::Packed(_) => Slot::Scalar {
            offset,
            kind: ScalarKind::I16,
        },
        CStore::Val(v) => cval_slot(v, offset),
    }
}

fn cval_slot(v: &CVal, offset: usize) -> Slot {
    let kind = match v {
        CVal::Num(0) => ScalarKind::I32,
        CVal::Num(1) => ScalarKind::I64,
        CVal::Num(2) => ScalarKind::F32,
        CVal::Num(3) => ScalarKind::F64,
        CVal::Num(_) => ScalarKind::V128,
        CVal::Ref(_, heap) => {
            return Slot::Ref {
                offset,
                kind: cheap_ref_kind(heap),
            }
        }
    };
    Slot::Scalar { offset, kind }
}

/// The reference hierarchy of a canonical heap type (mirrors `ref_kind` / `abs_decode`).
fn cheap_ref_kind(heap: &CHeap) -> RefKind {
    match heap {
        CHeap::Abs(0 | 1) | CHeap::Concrete(AggKind::Func, _) => RefKind::Func,
        CHeap::Abs(2 | 3) => RefKind::Extern,
        CHeap::Abs(9 | 10) => RefKind::Exn,
        CHeap::Abs(_) | CHeap::Concrete(AggKind::Struct | AggKind::Array, _) => RefKind::Any,
    }
}

fn cfield_check(f: &CField) -> StorageCheck {
    match &f.storage {
        CStore::Packed(0) => StorageCheck::I8,
        CStore::Packed(_) => StorageCheck::I16,
        CStore::Val(v) => cval_check(v),
    }
}

fn cval_check(v: &CVal) -> StorageCheck {
    match v {
        CVal::Num(0) => StorageCheck::I32,
        CVal::Num(1) => StorageCheck::I64,
        CVal::Num(2) => StorageCheck::F32,
        CVal::Num(3) => StorageCheck::F64,
        CVal::Num(_) => StorageCheck::V128,
        CVal::Ref(nullable, heap) => StorageCheck::Ref {
            nullable: *nullable,
            heap: cheap_check(heap),
        },
    }
}

fn cheap_check(heap: &CHeap) -> HeapCheck {
    match heap {
        CHeap::Abs(0) => HeapCheck::Func,
        CHeap::Abs(1) => HeapCheck::NoFunc,
        CHeap::Abs(2) => HeapCheck::Extern,
        CHeap::Abs(3) => HeapCheck::NoExtern,
        CHeap::Abs(4) => HeapCheck::Any,
        CHeap::Abs(5) => HeapCheck::Eq,
        CHeap::Abs(6) => HeapCheck::I31,
        CHeap::Abs(7) => HeapCheck::Struct,
        CHeap::Abs(8) => HeapCheck::Array,
        CHeap::Abs(9) => HeapCheck::Exn,
        CHeap::Abs(10) => HeapCheck::NoExn,
        CHeap::Abs(_) => HeapCheck::None,
        CHeap::Concrete(kind, CanonRef::Canon(id)) => HeapCheck::Concrete(*kind, *id),
        CHeap::Concrete(_, CanonRef::Rel(_)) => unreachable!("resolved body carries only Canon"),
    }
}

#[cfg(test)]
#[path = "layout_tests.rs"]
mod tests;
