//! 构造入口的类型桥接。
use crate::{And, Equal, Or, Ordered, PropertyQuery, Range, SortDirection};
use graph_core::PropertyKey;
use std::ops::Bound;

pub(crate) trait KeyBuilderInner: PropertyKey + Sized {
    fn eq_inner(self, value: Self::Value) -> Equal<Self>
    where
        Self::Value: Eq,
    {
        Equal { key: self, value }
    }
    fn range_inner(self, lower: Bound<Self::Value>, upper: Bound<Self::Value>) -> Range<Self>
    where
        Self::Value: Ord,
    {
        Range {
            key: self,
            lower,
            upper,
        }
    }
}
impl<K: PropertyKey> KeyBuilderInner for K {}
pub(crate) trait PredicateBuilderInner: PropertyQuery + Sized {
    fn and_inner<R: PropertyQuery<Model = Self::Model>>(self, right: R) -> And<Self, R> {
        And { left: self, right }
    }
    fn or_inner<R: PropertyQuery<Model = Self::Model>>(self, right: R) -> Or<Self, R> {
        Or { left: self, right }
    }
    fn ordered_inner<K: PropertyKey<Model = Self::Model>>(
        self,
        key: K,
        direction: SortDirection,
    ) -> Ordered<Self, K>
    where
        K::Value: Ord,
    {
        Ordered {
            filter: self,
            key,
            direction,
        }
    }
}
impl<Q: PropertyQuery> PredicateBuilderInner for Q {}
