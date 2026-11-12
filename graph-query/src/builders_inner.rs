//! 构造入口的类型桥接；新增行为明确未实现。
use crate::{And, Equal, Or, Ordered, PropertyQuery, Range, SortDirection};
use graph_core::PropertyKey;
use std::ops::Bound;

pub(crate) trait KeyBuilderInner: PropertyKey + Sized {
    fn eq_inner(self, _: Self::Value) -> Equal<Self>
    where
        Self::Value: Eq,
    {
        todo!("尚未实现等值条件构造")
    }
    fn range_inner(self, _: Bound<Self::Value>, _: Bound<Self::Value>) -> Range<Self>
    where
        Self::Value: Ord,
    {
        todo!("尚未实现范围条件构造")
    }
}
impl<K: PropertyKey> KeyBuilderInner for K {}
pub(crate) trait PredicateBuilderInner: PropertyQuery + Sized {
    fn and_inner<R: PropertyQuery<Model = Self::Model>>(self, _: R) -> And<Self, R> {
        todo!("尚未实现与条件构造")
    }
    fn or_inner<R: PropertyQuery<Model = Self::Model>>(self, _: R) -> Or<Self, R> {
        todo!("尚未实现或条件构造")
    }
    fn ordered_inner<K: PropertyKey<Model = Self::Model>>(
        self,
        _: K,
        _: SortDirection,
    ) -> Ordered<Self, K>
    where
        K::Value: Ord,
    {
        todo!("尚未实现排序条件构造")
    }
}
impl<Q: PropertyQuery> PredicateBuilderInner for Q {}
