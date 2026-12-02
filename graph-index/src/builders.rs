//! 类型化字段与条件构造入口；当前新构造方法为未实现设计壳。
#[path = "builders_inner.rs"]
mod builders_inner;
use crate::{And, Equal, Or, Ordered, PropertyQuery, Range, SortDirection};
use builders_inner::{KeyBuilderInner, PredicateBuilderInner};
use graph_core::PropertyKey;
use std::ops::Bound;

/// 所有字段键共用查询构造方法，不让 derive 为每字段重复算法。
pub trait PropertyQueryExt: PropertyKey + Sized {
    /// # 用途
    /// self 为字段键；value 为查询拥有的完整值；返回等值条件，不访问图。
    /// # Examples
    /// ```text
    /// // 公共调用及类型约束见 graph-index/tests/schema_contract.rs 和 schema_shape.rs。
    /// // 这是设计入口，配对执行算法尚未实现。
    /// ```
    fn eq(self, value: Self::Value) -> Equal<Self>
    where
        Self::Value: Eq,
    {
        self.eq_inner(value)
    }
    /// # 用途
    /// self 为字段键；lower/upper 为拥有型边界；不在构造期拒绝倒置区间。
    /// 后端按 Range 契约返回空结果，不在此读取图或建立索引。
    /// # Examples
    /// ```text
    /// // 公共调用及类型约束见 graph-index/tests/schema_contract.rs 和 schema_shape.rs。
    /// // 这是设计入口，配对执行算法尚未实现。
    /// ```
    fn range(self, lower: Bound<Self::Value>, upper: Bound<Self::Value>) -> Range<Self>
    where
        Self::Value: Ord,
    {
        self.range_inner(lower, upper)
    }
}
impl<K: PropertyKey> PropertyQueryExt for K {}

/// 过滤条件组合构造；Ordered 不实现 PropertyQuery，不能嵌套成谓词。
pub trait PredicateExt: PropertyQuery + Sized {
    /// # 用途
    /// self/right 为同一模型的过滤条件；返回逻辑与，不执行查询。
    /// # Examples
    /// ```text
    /// // 公共调用及类型约束见 graph-index/tests/schema_contract.rs 和 schema_shape.rs。
    /// // 这是设计入口，配对执行算法尚未实现。
    /// ```
    fn and<R: PropertyQuery<Model = Self::Model>>(self, right: R) -> And<Self, R> {
        self.and_inner(right)
    }
    /// # 用途
    /// self/right 为同一模型的过滤条件；返回逻辑或，执行时身份去重。
    /// # Examples
    /// ```text
    /// // 公共调用及类型约束见 graph-index/tests/schema_contract.rs 和 schema_shape.rs。
    /// // 这是设计入口，配对执行算法尚未实现。
    /// ```
    fn or<R: PropertyQuery<Model = Self::Model>>(self, right: R) -> Or<Self, R> {
        self.or_inner(right)
    }
    /// # 用途
    /// self 为过滤；key/direction 为同一模型单字段排序，不执行图扫描。
    /// # Examples
    /// ```text
    /// // 公共调用及类型约束见 graph-index/tests/schema_contract.rs 和 schema_shape.rs。
    /// // 这是设计入口，配对执行算法尚未实现。
    /// ```
    fn ordered<K: PropertyKey<Model = Self::Model>>(
        self,
        key: K,
        direction: SortDirection,
    ) -> Ordered<Self, K>
    where
        K::Value: Ord,
    {
        self.ordered_inner(key, direction)
    }
}
impl<Q: PropertyQuery> PredicateExt for Q {}
