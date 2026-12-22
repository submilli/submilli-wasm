//! The engine-owned canonical type registry: hash-cons whole rec groups → canonical type ids
//! (cross-module identity by structure), refcounted per group (drop-reclaimed), and materialize
//! the public handle types (`FuncType`/`StructType`/`ArrayType`) from a canonical id.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use super::keys::{
    array_body, body_key, body_kind, func_body, resolve, resolve_body, struct_body, CBody, CField,
    CGroup, CHeap, CStore, CType, CVal, CanonRef,
};
use super::{AggKind, CanonicalTypeId, Finality, GroupId, ModuleType, TypeInfo};
use crate::value::{FieldType, ValType};

/// A registered canonical type (body refs resolved to absolute canonical ids).
#[derive(Clone)]
struct CanonType {
    kind: AggKind,
    finality: Finality,
    supertype: Option<CanonicalTypeId>,
    body: CBody,
    info: Arc<TypeInfo>,
}

struct GroupRecord {
    key: CGroup,
    members: Vec<CanonicalTypeId>,
    /// Atomic so `Engine::incref_type` and non-final `Engine::decref_type` run under the
    /// `TypeRegistry` read lock instead of serializing concurrent stores on a write lock.
    refcount: AtomicU32,
}

/// The engine-owned canonical type registry (held behind a `RwLock`).
#[derive(Default)]
pub(crate) struct TypeRegistry {
    types: Vec<Option<CanonType>>,
    /// Parallel to `types`: each live canonical type's owning group (so a handle holding a
    /// `CanonicalTypeId` can find its group to incref/decref). `None` for free slots.
    type_to_group: Vec<Option<GroupId>>,
    free_types: Vec<CanonicalTypeId>,
    groups: Vec<Option<GroupRecord>>,
    free_groups: Vec<GroupId>,
    interned: HashMap<CGroup, GroupId>,
}

impl core::fmt::Debug for TypeRegistry {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("TypeRegistry")
            .field("types", &self.types.len())
            .field("groups", &self.interned.len())
            .finish_non_exhaustive()
    }
}

impl TypeRegistry {
    /// Interns a module's types (rec-group order). Returns per-module-type canonical ids + the
    /// registered group ids (with multiplicity) for the `Module` to release on drop.
    pub(crate) fn intern_module(
        &mut self,
        types: &[ModuleType],
    ) -> (Vec<CanonicalTypeId>, Vec<GroupId>) {
        let mut module_to_canon = vec![CanonicalTypeId::new(u32::MAX); types.len()];
        let mut registered = Vec::new();
        let mut i = 0usize;
        while i < types.len() {
            let base = i;
            let group = types[base].group;
            while i < types.len() && types[i].group == group {
                i += 1;
            }
            let key = self.build_key(types, base, i, &module_to_canon);
            let group_id = self.intern_group(key, i - base);
            let canon = self.groups[group_id.index()]
                .as_ref()
                .expect("just interned")
                .members
                .clone();
            for (pos, m) in (base..i).enumerate() {
                module_to_canon[m] = canon[pos];
            }
            registered.push(group_id);
        }
        (module_to_canon, registered)
    }

    /// Interns a single host-built composite type (a singleton rec group); `body`'s refs are
    /// already absolute canonical ids. Returns its canonical id and the registered group id.
    fn intern_one(
        &mut self,
        finality: Finality,
        supertype: Option<CanonicalTypeId>,
        body: CBody,
    ) -> (CanonicalTypeId, GroupId) {
        let key = vec![CType {
            finality,
            supertype: supertype.map(CanonRef::Canon),
            body,
        }];
        let group_id = self.intern_group(key, 1);
        let id = self.groups[group_id.index()]
            .as_ref()
            .expect("interned")
            .members[0];
        (id, group_id)
    }

    /// Interns a host-built func type, returning its canonical id and group id.
    pub(crate) fn intern_func(
        &mut self,
        params: &[ValType],
        results: &[ValType],
    ) -> (CanonicalTypeId, GroupId) {
        self.intern_one(Finality::Final, None, func_body(params, results))
    }

    /// Interns a host-built struct type, returning its canonical id and group id.
    pub(crate) fn intern_struct(
        &mut self,
        finality: Finality,
        supertype: Option<CanonicalTypeId>,
        fields: &[FieldType],
    ) -> (CanonicalTypeId, GroupId) {
        self.intern_one(finality, supertype, struct_body(fields))
    }

    /// Interns a host-built array type, returning its canonical id and group id.
    pub(crate) fn intern_array(
        &mut self,
        finality: Finality,
        supertype: Option<CanonicalTypeId>,
        field: &FieldType,
    ) -> (CanonicalTypeId, GroupId) {
        self.intern_one(finality, supertype, array_body(field))
    }

    /// Interns a host-built rec group (`RecGroupBuilder`). `members` is the group's IR; a body's
    /// concrete ref index `mi` resolves to a *sibling* (`mi < members.len()` → `Rel`) or to an
    /// already-canonical `externals[mi - members.len()]` (`Canon`). Returns the members' canonical
    /// ids + the group id.
    pub(crate) fn intern_host_group(
        &mut self,
        members: &[ModuleType],
        externals: &[CanonicalTypeId],
    ) -> (Vec<CanonicalTypeId>, GroupId) {
        let n = members.len();
        let cref = |mi: u32| {
            let mi = mi as usize;
            if mi < n {
                CanonRef::Rel(mi as u32)
            } else {
                CanonRef::Canon(externals[mi - n])
            }
        };
        let key: CGroup = members
            .iter()
            .map(|t| CType {
                finality: t.finality,
                supertype: t.supertype.map(cref),
                body: body_key(&t.body, &cref),
            })
            .collect();
        let group_id = self.intern_group(key, n);
        let ids = self.groups[group_id.index()]
            .as_ref()
            .expect("just interned")
            .members
            .clone();
        (ids, group_id)
    }

    /// Releases group ids (one decrement each); reclaims a group at refcount 0 (with the
    /// edge-decref cascade in [`decref_group`]).
    pub(crate) fn release(&mut self, group_ids: &[GroupId]) {
        for &g in group_ids {
            self.decref_group(g);
        }
    }

    /// Is canonical type `sub` a declared subtype of `sup`? Walks `sub`'s supertype chain.
    pub(crate) fn is_subtype(&self, sub: CanonicalTypeId, sup: CanonicalTypeId) -> bool {
        let mut cur = Some(sub);
        while let Some(id) = cur {
            if id == sup {
                return true;
            }
            cur = self
                .types
                .get(id.index())
                .and_then(|ty| ty.as_ref())
                .and_then(|ty| ty.supertype);
        }
        false
    }

    pub(crate) fn kind(&self, id: CanonicalTypeId) -> Option<AggKind> {
        self.types
            .get(id.index())
            .and_then(|t| t.as_ref())
            .map(|t| t.kind)
    }

    /// `None` if `id` is not a live type.
    pub(crate) fn finality(&self, id: CanonicalTypeId) -> Option<Finality> {
        Some(self.types.get(id.index())?.as_ref()?.finality)
    }

    /// Returns the precomputed immutable runtime metadata for `id`, or `None` if not a live type.
    pub(crate) fn type_info(&self, id: CanonicalTypeId) -> Option<Arc<TypeInfo>> {
        self.types
            .get(id.index())
            .and_then(|t| t.as_ref())
            .map(|t| Arc::clone(&t.info))
    }

    /// Number of currently-registered (live) rec groups — for leak/reclamation tests.
    pub(crate) fn live_group_count(&self) -> usize {
        self.interned.len()
    }

    /// Clones a func type's canonical (params, results) under the lock — phase 1 of materialization
    /// (the handle-building phase 2 runs lock-free, see the free `func_sig`).
    /// `None` if `id` is not a live func type.
    pub(super) fn func_body_raw(&self, id: CanonicalTypeId) -> Option<(Vec<CVal>, Vec<CVal>)> {
        match self.body(id)? {
            CBody::Func(p, r) => Some((p.clone(), r.clone())),
            _ => None,
        }
    }

    /// Clones a struct type's canonical fields under the lock (phase 1).
    /// `None` if `id` is not a live struct type.
    pub(super) fn struct_fields_raw(&self, id: CanonicalTypeId) -> Option<Vec<CField>> {
        match self.body(id)? {
            CBody::Struct(fields) => Some(fields.clone()),
            _ => None,
        }
    }

    /// Clones an array type's canonical element under the lock (phase 1).
    /// `None` if `id` is not a live array type.
    pub(super) fn array_field_raw(&self, id: CanonicalTypeId) -> Option<CField> {
        match self.body(id)? {
            CBody::Array(f) => Some(f.clone()),
            _ => None,
        }
    }

    fn body(&self, id: CanonicalTypeId) -> Option<&CBody> {
        Some(&self.types.get(id.index())?.as_ref()?.body)
    }

    // --- interning internals ---

    fn intern_group(&mut self, key: CGroup, len: usize) -> GroupId {
        if let Some(&g) = self.interned.get(&key) {
            self.incref_group(g);
            return g;
        }
        let g = self.free_groups.pop().unwrap_or_else(|| {
            self.groups.push(None);
            GroupId::new((self.groups.len() - 1) as u32)
        });
        let mut members = Vec::with_capacity(len);
        for _ in 0..len {
            let id = self.free_types.pop().unwrap_or_else(|| {
                self.types.push(None);
                self.type_to_group.push(None);
                CanonicalTypeId::new((self.types.len() - 1) as u32)
            });
            members.push(id);
        }
        let supers: Vec<Option<CanonicalTypeId>> = key
            .iter()
            .map(|ct| ct.supertype.as_ref().map(|r| resolve(r, &members)))
            .collect();
        for (pos, ct) in key.iter().enumerate() {
            let body = resolve_body(&ct.body, &members);
            let supertypes = self.ancestor_chain(supers[pos], &members, &supers);
            let info = Arc::new(TypeInfo::from_cbody(&body, supertypes));
            self.types[members[pos].index()] = Some(CanonType {
                kind: body_kind(&ct.body),
                finality: ct.finality,
                supertype: supers[pos],
                body,
                info,
            });
            self.type_to_group[members[pos].index()] = Some(g);
        }
        // Pin the groups this new group references (cross-group edges) — they must outlive it.
        for id in edge_canon_ids(&key) {
            if let Some(og) = self.type_to_group[id.index()] {
                self.incref_group(og);
            }
        }
        self.groups[g.index()] = Some(GroupRecord {
            key: key.clone(),
            members,
            refcount: AtomicU32::new(1),
        });
        self.interned.insert(key, g);
        g
    }

    /// Walks the strict supertype chain `[parent, grandparent, ...]` for a newly interned member.
    fn ancestor_chain(
        &self,
        first: Option<CanonicalTypeId>,
        members: &[CanonicalTypeId],
        group_supers: &[Option<CanonicalTypeId>],
    ) -> Arc<[CanonicalTypeId]> {
        let Some(start) = first else {
            return Arc::from([]);
        };
        let mut chain = Vec::new();
        let mut cur = Some(start);
        while let Some(id) = cur {
            if chain.contains(&id) {
                break;
            }
            chain.push(id);
            cur = if let Some(pos) = members.iter().position(|&m| m == id) {
                group_supers[pos]
            } else {
                self.types
                    .get(id.index())
                    .and_then(|ty| ty.as_ref())
                    .and_then(|ty| ty.supertype)
            };
        }
        chain.into()
    }

    pub(crate) fn incref_group(&mut self, g: GroupId) {
        let record = self
            .groups
            .get_mut(g.index())
            .and_then(Option::as_mut)
            .expect("type owner must reference a live group");
        let count = record.refcount.get_mut();
        *count = count
            .checked_add(1)
            .expect("type group reference count overflow");
    }

    /// Decrements a group's refcount; at zero, reclaims it — decref-ing its outgoing edges (which
    /// may cascade) via an explicit worklist, then freeing its type + group slots for reuse.
    pub(crate) fn decref_group(&mut self, g: GroupId) {
        let mut stack = vec![g];
        while let Some(g) = stack.pop() {
            let rec = self
                .groups
                .get_mut(g.index())
                .and_then(Option::as_mut)
                .expect("type owner must release a live group");
            let count = rec.refcount.get_mut();
            *count = count
                .checked_sub(1)
                .expect("type group reference count underflow");
            if *count > 0 {
                continue;
            }
            let rec = self.groups[g.index()].take().expect("present");
            self.interned.remove(&rec.key);
            for id in edge_canon_ids(&rec.key) {
                if let Some(og) = self.type_to_group[id.index()] {
                    stack.push(og); // cascade: decref the referenced group next
                }
            }
            for &m in &rec.members {
                self.types[m.index()] = None;
                self.type_to_group[m.index()] = None;
                self.free_types.push(m);
            }
            self.free_groups.push(g);
        }
    }

    /// Adds a registration under a shared read lock (caller holds a live handle to `id`).
    pub(crate) fn incref_type_shared(&self, id: CanonicalTypeId) {
        let g = self
            .group_of(id)
            .expect("type handle must reference a live canonical type");
        let record = self
            .groups
            .get(g.index())
            .and_then(Option::as_ref)
            .expect("type owner must reference a live group");
        let mut prev = record.refcount.load(Ordering::Relaxed);
        loop {
            let next = prev
                .checked_add(1)
                .expect("type group reference count overflow");
            match record.refcount.compare_exchange_weak(
                prev,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(actual) => prev = actual,
            }
        }
    }

    /// Fast-path decrement under a shared read lock. Returns `true` when `refcount > 1` was
    /// decremented in place; returns `false` when `refcount == 1` so the caller acquires the write
    /// lock to run [`decref_type`](Self::decref_type) and reclaim if still final.
    pub(crate) fn try_decref_type_shared(&self, id: CanonicalTypeId) -> bool {
        let g = self
            .group_of(id)
            .expect("type handle must reference a live canonical type");
        let record = self
            .groups
            .get(g.index())
            .and_then(Option::as_ref)
            .expect("type owner must reference a live group");
        let mut prev = record.refcount.load(Ordering::Acquire);
        while prev > 1 {
            match record.refcount.compare_exchange_weak(
                prev,
                prev - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => prev = actual,
            }
        }
        false
    }

    /// Removes a registration from the group owning `id` (a handle was dropped).
    pub(crate) fn decref_type(&mut self, id: CanonicalTypeId) {
        let g = self
            .group_of(id)
            .expect("type handle must reference a live canonical type");
        self.decref_group(g);
    }

    /// The group owning `id`, or `None` if `id` is not a live type.
    fn group_of(&self, id: CanonicalTypeId) -> Option<GroupId> {
        *self.type_to_group.get(id.index())?
    }

    fn build_key(
        &self,
        types: &[ModuleType],
        base: usize,
        end: usize,
        module_to_canon: &[CanonicalTypeId],
    ) -> CGroup {
        let cref = |m: u32| -> CanonRef {
            let mi = m as usize;
            if mi >= base && mi < end {
                CanonRef::Rel((mi - base) as u32)
            } else {
                CanonRef::Canon(module_to_canon[mi])
            }
        };
        types[base..end]
            .iter()
            .map(|t| CType {
                finality: t.finality,
                supertype: t.supertype.map(cref),
                body: body_key(&t.body, &cref),
            })
            .collect()
    }
}

// --- cross-group edge tracing (the absolute canonical ids a group's key references) ---

/// The canonical ids a group's key references *outside itself* — i.e. `CanonRef::Canon` entries in
/// supertypes and bodies (siblings are `Rel` and excluded). One entry per occurrence (refcount
/// incref/decref are symmetric over this, so duplicates balance).
fn edge_canon_ids(key: &CGroup) -> Vec<CanonicalTypeId> {
    let mut out = Vec::new();
    for ct in key {
        if let Some(CanonRef::Canon(id)) = &ct.supertype {
            out.push(*id);
        }
        body_canon_ids(&ct.body, &mut out);
    }
    out
}

fn body_canon_ids(b: &CBody, out: &mut Vec<CanonicalTypeId>) {
    match b {
        CBody::Func(p, r) => {
            for v in p.iter().chain(r) {
                val_canon_id(v, out);
            }
        }
        CBody::Struct(fields) => {
            for f in fields {
                field_canon_id(f, out);
            }
        }
        CBody::Array(f) => field_canon_id(f, out),
    }
}

fn field_canon_id(f: &CField, out: &mut Vec<CanonicalTypeId>) {
    if let CStore::Val(v) = &f.storage {
        val_canon_id(v, out);
    }
}

fn val_canon_id(v: &CVal, out: &mut Vec<CanonicalTypeId>) {
    if let CVal::Ref(_, CHeap::Concrete(_, CanonRef::Canon(id))) = v {
        out.push(*id);
    }
}

#[cfg(test)]
#[path = "registry_tests.rs"]
mod tests;
