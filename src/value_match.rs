//! Store-aware dynamic value validation and boundary argument coercion.

use crate::canon::{AggKind, CanonicalTypeId, HeapCheck, StorageCheck};
use crate::func::Func;
use crate::store::{FuncEntity, StoreInner};
use crate::value::{FuncType, HeapType, Val, ValType};
use crate::{Error, Result};

/// Value/type compatibility that does not need store metadata. Concrete reference types are
/// checked by [`val_matches_in_store`]; this predicate still rejects cross-hierarchy references
/// and nulls supplied for non-nullable types.
pub(crate) fn val_matches(val: &Val, ty: &ValType) -> bool {
    use crate::value::HeapType as H;

    match (val, ty) {
        (Val::I32(_), ValType::I32)
        | (Val::I64(_), ValType::I64)
        | (Val::F32(_), ValType::F32)
        | (Val::F64(_), ValType::F64)
        | (Val::V128(_), ValType::V128) => true,
        (Val::FuncRef(v), ValType::Ref(r)) => match r.heap_type() {
            H::NoFunc => v.is_none() && r.is_nullable(),
            H::Func | H::ConcreteFunc(_) => v.is_some() || r.is_nullable(),
            _ => false,
        },
        (Val::ExternRef(v), ValType::Ref(r)) => match r.heap_type() {
            H::NoExtern => v.is_none() && r.is_nullable(),
            H::Extern => v.is_some() || r.is_nullable(),
            _ => false,
        },
        (Val::ExnRef(v), ValType::Ref(r)) => match r.heap_type() {
            H::NoExn => v.is_none() && r.is_nullable(),
            H::Exn => v.is_some() || r.is_nullable(),
            _ => false,
        },
        (Val::AnyRef(v), ValType::Ref(r)) => {
            if matches!(r.heap_type(), H::None) {
                v.is_none() && r.is_nullable()
            } else {
                (v.is_some() || r.is_nullable())
                    && matches!(
                        r.heap_type(),
                        H::Any
                            | H::Eq
                            | H::I31
                            | H::Struct
                            | H::ConcreteStruct(_)
                            | H::Array
                            | H::ConcreteArray(_)
                    )
            }
        }
        _ => false,
    }
}

/// Store-aware value/type compatibility for dynamic calls. Besides the variant/nullability checks
/// in [`val_matches`], this validates concrete heap types and live managed references.
pub(crate) fn val_matches_in_store(inner: &StoreInner, val: &Val, ty: &ValType) -> Result<bool> {
    use crate::value::HeapType as H;

    if !val_matches(val, ty) {
        return Ok(false);
    }
    let ValType::Ref(r) = ty else {
        return Ok(true);
    };
    validate_live_reference(inner, val)?;
    match (val, r.heap_type()) {
        (Val::FuncRef(Some(f)), H::ConcreteFunc(expected)) => {
            Ok(concrete_func_matches(inner, *f, expected))
        }
        (Val::AnyRef(Some(v)), expected) => anyref_matches(inner, *v, expected),
        _ => Ok(true),
    }
}

/// Store-aware compatibility for values supplied as call arguments. WebAssembly's host-facing
/// `ref.host` representation arrives as an externref and may be passed to an `anyref` parameter;
/// [`coerce_args`] internalizes that value before execution. Other hierarchy crossings remain
/// type mismatches.
pub(crate) fn arg_matches_in_store(inner: &StoreInner, val: &Val, ty: &ValType) -> Result<bool> {
    let (Val::ExternRef(value), ValType::Ref(reference_type)) = (val, ty) else {
        return val_matches_in_store(inner, val, ty);
    };
    if value.is_some() && matches!(reference_type.heap_type(), HeapType::Any) {
        validate_live_reference(inner, val)?;
        return Ok(true);
    }
    val_matches_in_store(inner, val, ty)
}

fn validate_live_reference(inner: &StoreInner, val: &Val) -> Result<()> {
    use crate::store::{decode_anyref_handle, AnyRefHandle};

    match val {
        Val::FuncRef(Some(func)) => {
            if func.store != 0 && func.store != inner.store_id() {
                return Err(Error::msg(
                    "function reference belongs to a different store",
                ));
            }
            let _ = inner.func(*func);
        }
        Val::ExternRef(Some(reference)) => {
            if !reference.belongs_to_store(inner) {
                return Err(Error::msg("externref belongs to a different store"));
            }
            let _ = inner.externref_checked(*reference)?;
        }
        Val::AnyRef(Some(reference)) => {
            if !reference.belongs_to_store(inner) {
                return Err(Error::msg("anyref belongs to a different store"));
            }
            if matches!(decode_anyref_handle(reference.raw()), AnyRefHandle::Slot(_)) {
                reference.gc_slot_checked(inner)?;
            }
        }
        Val::ExnRef(Some(reference)) => {
            if !reference.belongs_to_store(inner) {
                return Err(Error::msg("exnref belongs to a different store"));
            }
            let _ = inner.exn_checked(*reference)?;
        }
        _ => {}
    }
    Ok(())
}

fn func_canonical_id(inner: &StoreInner, func: Func) -> CanonicalTypeId {
    match inner.func(func) {
        FuncEntity::Wasm {
            instance,
            func_index,
        } => inner
            .instance(*instance)
            .module
            .inner()
            .func_type_id(*func_index),
        FuncEntity::Host { ty, .. } => ty.canonical_id(),
        #[cfg(feature = "async")]
        FuncEntity::HostAsync { ty, .. } => ty.canonical_id(),
    }
}

fn concrete_func_matches(inner: &StoreInner, func: Func, expected: &FuncType) -> bool {
    let actual = func_canonical_id(inner, func);
    inner.object_is_subtype(actual, expected.canonical_id())
}

fn anyref_matches(
    inner: &StoreInner,
    reference: crate::value::Rooted<crate::value::AnyRef>,
    expected: &HeapType,
) -> Result<bool> {
    use crate::store::{decode_anyref_handle, AnyRefHandle, ObjKind};

    let AnyRefHandle::Slot(_) = decode_anyref_handle(reference.raw()) else {
        return Ok(matches!(
            expected,
            HeapType::Any | HeapType::Eq | HeapType::I31
        ));
    };
    let slot = reference.gc_slot_checked(inner)?;
    let object = inner
        .gc_object(slot)
        .ok_or_else(|| Error::msg("stale gc reference (object was collected)"))?;
    Ok(match expected {
        HeapType::Any => true,
        HeapType::Eq => object.header.kind != ObjKind::Extern,
        HeapType::Struct => object.header.kind == ObjKind::Struct,
        HeapType::Array => object.header.kind == ObjKind::Array,
        HeapType::ConcreteStruct(expected) if object.header.kind == ObjKind::Struct => {
            inner.object_is_subtype(object.header.type_id, expected.canonical_id())
        }
        HeapType::ConcreteArray(expected) if object.header.kind == ObjKind::Array => {
            inner.object_is_subtype(object.header.type_id, expected.canonical_id())
        }
        _ => false,
    })
}

/// Handle-free equivalent of `field_value_matches` using precomputed [`StorageCheck`] metadata
/// from `StoreInner::type_info`, avoiding `Engine::types` locks and handle materialization.
pub(crate) fn storage_check_matches(
    inner: &StoreInner,
    check: StorageCheck,
    val: &Val,
) -> Result<bool> {
    match check {
        StorageCheck::I8 | StorageCheck::I16 | StorageCheck::I32 => Ok(matches!(val, Val::I32(_))),
        StorageCheck::I64 => Ok(matches!(val, Val::I64(_))),
        StorageCheck::F32 => Ok(matches!(val, Val::F32(_))),
        StorageCheck::F64 => Ok(matches!(val, Val::F64(_))),
        StorageCheck::V128 => Ok(matches!(val, Val::V128(_))),
        StorageCheck::Ref { nullable, heap } => ref_check_matches(inner, nullable, heap, val),
    }
}

fn ref_check_matches(
    inner: &StoreInner,
    nullable: bool,
    heap: HeapCheck,
    val: &Val,
) -> Result<bool> {
    if !ref_shape_matches(val, nullable, heap) {
        return Ok(false);
    }
    validate_live_reference(inner, val)?;
    match (val, heap) {
        (Val::FuncRef(Some(f)), HeapCheck::Concrete(AggKind::Func, expected)) => {
            Ok(inner.object_is_subtype(func_canonical_id(inner, *f), expected))
        }
        (Val::AnyRef(Some(v)), expected) => anyref_matches_check(inner, *v, expected),
        _ => Ok(true),
    }
}

fn ref_shape_matches(val: &Val, nullable: bool, heap: HeapCheck) -> bool {
    use HeapCheck as H;
    match (val, heap) {
        (Val::FuncRef(v), H::NoFunc) => v.is_none() && nullable,
        (Val::FuncRef(v), H::Func | H::Concrete(AggKind::Func, _)) => v.is_some() || nullable,
        (Val::ExternRef(v), H::NoExtern) => v.is_none() && nullable,
        (Val::ExternRef(v), H::Extern) => v.is_some() || nullable,
        (Val::ExnRef(v), H::NoExn) => v.is_none() && nullable,
        (Val::ExnRef(v), H::Exn) => v.is_some() || nullable,
        (Val::AnyRef(v), H::None) => v.is_none() && nullable,
        (
            Val::AnyRef(v),
            H::Any
            | H::Eq
            | H::I31
            | H::Struct
            | H::Array
            | H::Concrete(AggKind::Struct | AggKind::Array, _),
        ) => v.is_some() || nullable,
        _ => false,
    }
}

fn anyref_matches_check(
    inner: &StoreInner,
    reference: crate::value::Rooted<crate::value::AnyRef>,
    expected: HeapCheck,
) -> Result<bool> {
    use crate::store::{decode_anyref_handle, AnyRefHandle, ObjKind};

    let AnyRefHandle::Slot(_) = decode_anyref_handle(reference.raw()) else {
        return Ok(matches!(
            expected,
            HeapCheck::Any | HeapCheck::Eq | HeapCheck::I31
        ));
    };
    let slot = reference.gc_slot_checked(inner)?;
    let object = inner
        .gc_object(slot)
        .ok_or_else(|| Error::msg("stale gc reference (object was collected)"))?;
    Ok(match expected {
        HeapCheck::Any => true,
        HeapCheck::Eq => object.header.kind != ObjKind::Extern,
        HeapCheck::Struct => object.header.kind == ObjKind::Struct,
        HeapCheck::Array => object.header.kind == ObjKind::Array,
        HeapCheck::Concrete(AggKind::Struct, expected) if object.header.kind == ObjKind::Struct => {
            inner.object_is_subtype(object.header.type_id, expected)
        }
        HeapCheck::Concrete(AggKind::Array, expected) if object.header.kind == ObjKind::Array => {
            inner.object_is_subtype(object.header.type_id, expected)
        }
        _ => false,
    })
}

pub(crate) fn ensure_values_match(
    inner: &StoreInner,
    values: &[Val],
    types: &[ValType],
    context: &'static str,
) -> Result<()> {
    if values.len() != types.len() {
        return Err(crate::error::InternalError::ResultShape(context).into());
    }
    for (value, ty) in values.iter().zip(types) {
        // A number matches exactly its own type — `val_matches_in_store` decides no more for
        // it; inline here because every host-call result passes through (~6% of a host call).
        let numeric = matches!(
            (value, ty),
            (Val::I32(_), ValType::I32)
                | (Val::I64(_), ValType::I64)
                | (Val::F32(_), ValType::F32)
                | (Val::F64(_), ValType::F64)
        );
        if !numeric && !val_matches_in_store(inner, value, ty)? {
            return Err(crate::error::InternalError::ResultShape(context).into());
        }
    }
    Ok(())
}

/// Internalizes a host externref accepted by [`arg_matches_in_store`] for an `anyref` parameter.
/// The untyped operand stack stores only a bare handle, so leaving the cross-hierarchy value as an
/// externref would make execution read it against the wrong arena. Other arguments pass through
/// untouched. See ARCHITECTURE §6.
/// Borrows `params` unchanged when nothing needs internalizing (the common case: no allocation).
pub(crate) fn coerce_args<'a>(
    inner: &mut StoreInner,
    params: &'a [Val],
    param_tys: &[ValType],
) -> Result<std::borrow::Cow<'a, [Val]>> {
    if !params
        .iter()
        .zip(param_tys)
        .any(|(v, t)| needs_coercion(v, t))
    {
        return Ok(std::borrow::Cow::Borrowed(params));
    }
    let coerced = params
        .iter()
        .zip(param_tys)
        .map(|(&v, pty)| coerce_arg(inner, v, pty))
        .collect::<Result<Vec<Val>>>()?;
    Ok(std::borrow::Cow::Owned(coerced))
}

fn needs_coercion(v: &Val, ty: &ValType) -> bool {
    matches!((v, ty), (Val::ExternRef(Some(_)), ValType::Ref(rt)) if matches!(rt.heap_type(), HeapType::Any))
}

fn coerce_arg(inner: &mut StoreInner, v: Val, ty: &ValType) -> Result<Val> {
    if needs_coercion(&v, ty) {
        inner.any_convert_extern(v)
    } else {
        Ok(v)
    }
}
