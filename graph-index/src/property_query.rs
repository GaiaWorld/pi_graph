//! 可供扫描、索引与异步后端共同解释的类型化条件树。
//! 条件结构不保存图、游标或索引，不承诺后端均支持所有组合执行策略。
use graph_core::PropertyKey;
use std::ops::Bound;

/// 结构化条件所属的业务模型；用于阻止跨节点/边模型的条件组合。
/// 该协议仅标记类型关系，不提供执行默认值，也不把任意闭包反推为索引查询。
pub trait PropertyQuery {
    /// 全部叶条件读取的同一个业务模型。
    type Model: ?Sized;
}

/// 属性等值条件；不匹配的业务变体为 false。
/// 采用字段类型的 Eq 语义，不自动转换字符串、数字或可空值。
pub struct Equal<K: PropertyKey>
where
    K::Value: Eq,
{
    /// 带所属模型及值类型的字段标识。
    pub key: K,
    /// 查询拥有的完整比较值；其借用随查询交给执行后端。
    pub value: K::Value,
}
impl<K: PropertyKey> PropertyQuery for Equal<K>
where
    K::Value: Eq,
{
    type Model = K::Model;
}

/// 属性范围条件；采用 Ord 全序，避免扫描和排序索引对不可比较值各自解释。
/// 变体不匹配为 false；下界大于上界或相等且任一端排除时为空结果，不 panic。
/// Unbounded 表示不限制该端；不承诺结果按值排序。
pub struct Range<K: PropertyKey>
where
    K::Value: Ord,
{
    /// 读取同一模型字段的类型化标识。
    pub key: K,
    /// 下界，可包含、排除或无界；拥有完整字段值。
    pub lower: Bound<K::Value>,
    /// 上界，可包含、排除或无界；拥有完整字段值。
    pub upper: Bound<K::Value>,
}
impl<K: PropertyKey> PropertyQuery for Range<K>
where
    K::Value: Ord,
{
    type Model = K::Model;
}

/// 两条件的逻辑与；类型层面要求所属模型相同。
///
/// 不同模型的条件不能组合，即使两侧均无字段约束。
/// ```compile_fail,E0271
/// use graph_index::{All, And};
/// use std::marker::PhantomData;
/// let _query = And {
///     left: All::<u32> { model: PhantomData },
///     right: All::<String> { model: PhantomData },
/// };
/// ```
/// 后端可选择候选集顺序，结果集合必须同时满足两侧条件，不能产生重复身份。
pub struct And<L, R>
where
    L: PropertyQuery,
    R: PropertyQuery<Model = L::Model>,
{
    /// 左条件，不约定优先执行。
    pub left: L,
    /// 同一模型上的右条件。
    pub right: R,
}
impl<L, R> PropertyQuery for And<L, R>
where
    L: PropertyQuery,
    R: PropertyQuery<Model = L::Model>,
{
    type Model = L::Model;
}

/// 两条件的逻辑或；结果集合为并集，交集中的身份只能交付一次。
/// 不要求两侧都存在索引，不匹配某侧属性的变体仍可由另一侧命中。
pub struct Or<L, R>
where
    L: PropertyQuery,
    R: PropertyQuery<Model = L::Model>,
{
    /// 左条件，不约定优先执行。
    pub left: L,
    /// 同一模型上的右条件。
    pub right: R,
}
impl<L, R> PropertyQuery for Or<L, R>
where
    L: PropertyQuery,
    R: PropertyQuery<Model = L::Model>,
{
    type Model = L::Model;
}
