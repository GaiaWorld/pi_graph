//! 显式排序查询；普通 NodeSearch/EdgeSearch 的条件查询不因此获得排序保证。
use crate::PropertyQuery;
use graph_core::PropertyKey;

/// 按字段值比较的方向；同值身份的相对次序未指定。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortDirection {
    /// 字段值从小到大。
    Ascending,
    /// 字段值从大到小。
    Descending,
}

/// 在同一模型的过滤结果上按一个字段排序；不是多字段复合排序。
/// 排序字段不适用于某变体时排除该元素；`Option<T>` 按其 Ord 排序，不当作缺失字段。
/// 没有可用排序索引时允许扫描后排序，匹配集合和字段值顺序必须一致。
pub struct Ordered<Q, K>
where
    Q: PropertyQuery,
    K: PropertyKey<Model = Q::Model>,
    K::Value: Ord,
{
    /// 原始过滤条件，可为范围或 And/Or；不可包含另一个 Ordered。
    pub filter: Q,
    /// 单个排序字段，与过滤条件所属业务模型相同。
    pub key: K,
    /// 值比较方向；相同值的身份顺序不稳定，不支持稳定分页令牌。
    pub direction: SortDirection,
}

/// 匹配模型全部元素，供无过滤的显式排序或完整扫描使用。
/// 不要求业务模型 Clone，也不自动匹配当前图视图外的身份。
pub struct All<M: ?Sized> {
    /// 只绑定模型类型，不拥有模型或要求 static。
    pub model: std::marker::PhantomData<fn(&M)>,
}
impl<M: ?Sized> PropertyQuery for All<M> {
    type Model = M;
}
