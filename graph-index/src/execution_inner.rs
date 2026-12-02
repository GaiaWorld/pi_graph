//! 条件候选、复核与排序。
use super::*;
use crate::{PropertyQuery, SortDirection};
use std::{
    collections::HashSet,
    ops::{Bound, RangeBounds},
};

impl<M: ?Sized> All<M> {
    pub(super) fn matches_inner(&self, _: &M) -> bool {
        true
    }
}

impl<K: PropertyKey> Equal<K>
where
    K::Value: Eq,
{
    pub(super) fn matches_inner(&self, model: &K::Model) -> bool {
        self.key.read(model) == Some(&self.value)
    }
}

impl<K: PropertyKey> Range<K>
where
    K::Value: Ord,
{
    pub(super) fn matches_inner(&self, model: &K::Model) -> bool {
        let bounds = (self.lower.as_ref(), self.upper.as_ref());
        self.key
            .read(model)
            .is_some_and(|value| bounds.contains(value))
    }
}

pub(super) trait ExecutionInner<M: ?Sized, I: Copy + Eq + Hash, S> {
    fn matches_inner(&self, model: &M) -> bool;
    fn candidates_inner(&self, indexes: &S) -> Option<Vec<I>>;

    fn execute_inner<'a>(&self, rows: impl Iterator<Item = (I, &'a M)>, indexes: &S) -> Vec<I>
    where
        M: 'a,
    {
        matching_rows(rows, self.candidates_inner(indexes), |model| {
            self.matches_inner(model)
        })
        .map(|(id, _)| id)
        .collect()
    }
}

fn matching_rows<'a, M: ?Sized + 'a, I: Copy + Eq + Hash>(
    rows: impl Iterator<Item = (I, &'a M)>,
    candidates: Option<Vec<I>>,
    matches: impl Fn(&M) -> bool,
) -> impl Iterator<Item = (I, &'a M)> {
    let candidates = candidates.map(|ids| ids.into_iter().collect::<HashSet<_>>());
    let mut seen = HashSet::new();
    rows.filter(move |(id, model)| {
        candidates.as_ref().is_none_or(|ids| ids.contains(id)) && matches(model) && seen.insert(*id)
    })
}

impl<M: ?Sized, I: Copy + Eq + Hash, S> ExecutionInner<M, I, S> for All<M> {
    fn matches_inner(&self, model: &M) -> bool {
        self.matches_inner(model)
    }
    fn candidates_inner(&self, _: &S) -> Option<Vec<I>> {
        None
    }
}

impl<K: PropertyKey, I: Copy + Eq + Hash, S: FieldLookup<K, I>> ExecutionInner<K::Model, I, S>
    for Equal<K>
where
    K::Value: Eq,
{
    fn matches_inner(&self, model: &K::Model) -> bool {
        self.matches_inner(model)
    }
    fn candidates_inner(&self, indexes: &S) -> Option<Vec<I>> {
        indexes.equal(&self.key, &self.value)
    }
}

impl<K: PropertyKey, I: Copy + Eq + Hash, S: FieldLookup<K, I>> ExecutionInner<K::Model, I, S>
    for Range<K>
where
    K::Value: Ord,
{
    fn matches_inner(&self, model: &K::Model) -> bool {
        self.matches_inner(model)
    }
    fn candidates_inner(&self, indexes: &S) -> Option<Vec<I>> {
        use Bound::{Excluded, Included};
        match (&self.lower, &self.upper) {
            (Included(lower), Included(upper)) if lower > upper => Some(Vec::new()),
            (Included(lower) | Excluded(lower), Included(upper) | Excluded(upper))
                if lower >= upper
                    && !matches!((&self.lower, &self.upper), (Included(_), Included(_))) =>
            {
                Some(Vec::new())
            }
            _ => indexes.range(&self.key, &self.lower, &self.upper),
        }
    }
}

impl<M: ?Sized, I: Copy + Eq + Hash, S, L: Evaluate<M, I, S>, R: Evaluate<M, I, S>>
    ExecutionInner<M, I, S> for And<L, R>
{
    fn matches_inner(&self, model: &M) -> bool {
        self.left.matches(model) && self.right.matches(model)
    }
    fn candidates_inner(&self, indexes: &S) -> Option<Vec<I>> {
        self.left
            .candidates(indexes)
            .or_else(|| self.right.candidates(indexes))
    }
}

impl<M: ?Sized, I: Copy + Eq + Hash, S, L: Evaluate<M, I, S>, R: Evaluate<M, I, S>>
    ExecutionInner<M, I, S> for Or<L, R>
{
    fn matches_inner(&self, model: &M) -> bool {
        self.left.matches(model) || self.right.matches(model)
    }
    fn candidates_inner(&self, indexes: &S) -> Option<Vec<I>> {
        let mut seen = HashSet::new();
        Some(
            self.left
                .candidates(indexes)?
                .into_iter()
                .chain(self.right.candidates(indexes)?)
                .filter(|id| seen.insert(*id))
                .collect(),
        )
    }
}

impl<K: PropertyKey, Q: PropertyQuery<Model = K::Model>> Ordered<Q, K>
where
    K::Value: Ord,
{
    pub(super) fn execute_inner<'a, I, S>(
        &self,
        rows: impl Iterator<Item = (I, &'a K::Model)>,
        indexes: &S,
    ) -> Vec<I>
    where
        K::Model: 'a,
        I: Copy + Eq + Hash,
        Q: Evaluate<K::Model, I, S>,
        S: FieldLookup<K, I>,
    {
        let rows = matching_rows(rows, self.filter.candidates(indexes), |model| {
            self.filter.matches(model)
        });
        let pairs = rows.filter_map(|(id, model)| Some((id, self.key.read(model)?)));
        if let Some(ordered) = indexes.ordered(&self.key, self.direction) {
            let mut eligible: HashSet<_> = pairs.map(|(id, _)| id).collect();
            return ordered
                .into_iter()
                .filter(|id| eligible.remove(id))
                .collect();
        }
        let mut pairs: Vec<_> = pairs.collect();
        pairs.sort_unstable_by(|(_, left), (_, right)| match self.direction {
            SortDirection::Ascending => left.cmp(right),
            SortDirection::Descending => right.cmp(left),
        });
        pairs.into_iter().map(|(id, _)| id).collect()
    }
}
