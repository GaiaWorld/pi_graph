//! 具体结构条件的后端适配壳；执行算法尚未实现。
#[path = "execution_inner.rs"]
mod execution_inner;
use crate::schema::{Evaluate, ExecuteQuery, FieldLookup};
use execution_inner::ExecutionInner;
use graph_core::PropertyKey;
use graph_query::{All, And, Equal, Or, Ordered, Range};
use std::hash::Hash;
impl<M: ?Sized, I: Copy + Eq + Hash, S> Evaluate<M, I, S> for All<M> {
    /// # 用途
    /// self 为结构条件，model 为同模型数据；精确复核，不读写索引。
    fn matches(&self, model: &M) -> bool {
        self.matches_inner(model)
    }
    /// # 用途
    /// self 为条件，indexes 为同一稳定状态索引；None 扫描，Some 为完整去重候选。
    /// And 可取任一完整侧，Or 只在两侧完整时合并，否则扫描。
    fn candidates(&self, indexes: &S) -> Option<Vec<I>> {
        self.candidates_inner(indexes)
    }
}
impl<M: ?Sized, I: Copy + Eq + Hash, S> ExecuteQuery<M, I, S> for All<M> {
    /// # 用途
    /// self 为过滤，rows 为有效记录，indexes 为同图状态；精确复核并去重，无序返回。
    /// 不修改状态；当前执行入口尚未实现。
    fn execute<'a>(&self, rows: impl Iterator<Item = (I, &'a M)>, indexes: &S) -> Vec<I>
    where
        M: 'a,
    {
        // 设计已确认：公共无序执行流程（唯一主体）：取得完整候选；无候选则扫描全部 rows。
        // 按候选完整身份限制行流，逐行精确复核并按身份去重，返回无序完整身份。
        // All 无条件匹配，不限制候选；输入无匹配时返回空，不修改模型或索引。
        self.execute_inner(rows, indexes)
    }
}
impl<K: PropertyKey, I: Copy + Eq + Hash, S> Evaluate<K::Model, I, S> for Equal<K>
where
    K::Value: Eq,
    S: FieldLookup<K, I>,
{
    /// # 用途
    /// self 为结构条件，model 为同模型数据；精确复核，不读写索引。
    fn matches(&self, model: &K::Model) -> bool {
        self.matches_inner(model)
    }
    /// # 用途
    /// self 为条件，indexes 为同一稳定状态索引；None 扫描，Some 为完整去重候选。
    /// And 可取任一完整侧，Or 只在两侧完整时合并，否则扫描。
    fn candidates(&self, indexes: &S) -> Option<Vec<I>> {
        self.candidates_inner(indexes)
    }
}
impl<K: PropertyKey, I: Copy + Eq + Hash, S> ExecuteQuery<K::Model, I, S> for Equal<K>
where
    K::Value: Eq,
    S: FieldLookup<K, I>,
{
    /// # 用途
    /// self 为过滤，rows 为有效记录，indexes 为同图状态；精确复核并去重，无序返回。
    /// 不修改状态；当前执行入口尚未实现。
    fn execute<'a>(&self, rows: impl Iterator<Item = (I, &'a K::Model)>, indexes: &S) -> Vec<I>
    where
        K::Model: 'a,
    {
        // 设计已确认：公共执行流程见 <All<K::Model> as ExecuteQuery<K::Model, I, S>>::execute。
        // 差异：按字段等值取得候选，并以 Equal::matches 精确复核。
        self.execute_inner(rows, indexes)
    }
}
impl<K: PropertyKey, I: Copy + Eq + Hash, S> Evaluate<K::Model, I, S> for Range<K>
where
    K::Value: Ord,
    S: FieldLookup<K, I>,
{
    /// # 用途
    /// self 为结构条件，model 为同模型数据；精确复核，不读写索引。
    fn matches(&self, model: &K::Model) -> bool {
        self.matches_inner(model)
    }
    /// # 用途
    /// self 为条件，indexes 为同一稳定状态索引；None 扫描，Some 为完整去重候选。
    /// And 可取任一完整侧，Or 只在两侧完整时合并，否则扫描。
    fn candidates(&self, indexes: &S) -> Option<Vec<I>> {
        self.candidates_inner(indexes)
    }
}
impl<K: PropertyKey, I: Copy + Eq + Hash, S> ExecuteQuery<K::Model, I, S> for Range<K>
where
    K::Value: Ord,
    S: FieldLookup<K, I>,
{
    /// # 用途
    /// self 为过滤，rows 为有效记录，indexes 为同图状态；精确复核并去重，无序返回。
    /// 不修改状态；当前执行入口尚未实现。
    fn execute<'a>(&self, rows: impl Iterator<Item = (I, &'a K::Model)>, indexes: &S) -> Vec<I>
    where
        K::Model: 'a,
    {
        // 设计已确认：公共执行流程见 <All<K::Model> as ExecuteQuery<K::Model, I, S>>::execute。
        // 差异：按字段范围取得候选；边界为空时无匹配，以 Range::matches 复核。
        self.execute_inner(rows, indexes)
    }
}
impl<M: ?Sized, L, R, I: Copy + Eq + Hash, S> Evaluate<M, I, S> for And<L, R>
where
    L: Evaluate<M, I, S>,
    R: Evaluate<M, I, S>,
{
    /// # 用途
    /// self 为结构条件，model 为同模型数据；精确复核，不读写索引。
    fn matches(&self, model: &M) -> bool {
        self.matches_inner(model)
    }
    /// # 用途
    /// self 为条件，indexes 为同一稳定状态索引；None 扫描，Some 为完整去重候选。
    /// And 可取任一完整侧，Or 只在两侧完整时合并，否则扫描。
    fn candidates(&self, indexes: &S) -> Option<Vec<I>> {
        self.candidates_inner(indexes)
    }
}
impl<M: ?Sized, L, R, I: Copy + Eq + Hash, S> ExecuteQuery<M, I, S> for And<L, R>
where
    L: Evaluate<M, I, S>,
    R: Evaluate<M, I, S>,
{
    /// # 用途
    /// self 为过滤，rows 为有效记录，indexes 为同图状态；精确复核并去重，无序返回。
    /// 不修改状态；当前执行入口尚未实现。
    fn execute<'a>(&self, rows: impl Iterator<Item = (I, &'a M)>, indexes: &S) -> Vec<I>
    where
        M: 'a,
    {
        // 设计已确认：公共执行流程见 <All<M> as ExecuteQuery<M, I, S>>::execute。
        // 差异：可使用任一完整侧的候选，复核时必须同时满足左右条件。
        self.execute_inner(rows, indexes)
    }
}
impl<M: ?Sized, L, R, I: Copy + Eq + Hash, S> Evaluate<M, I, S> for Or<L, R>
where
    L: Evaluate<M, I, S>,
    R: Evaluate<M, I, S>,
{
    /// # 用途
    /// self 为结构条件，model 为同模型数据；精确复核，不读写索引。
    fn matches(&self, model: &M) -> bool {
        self.matches_inner(model)
    }
    /// # 用途
    /// self 为条件，indexes 为同一稳定状态索引；None 扫描，Some 为完整去重候选。
    /// And 可取任一完整侧，Or 只在两侧完整时合并，否则扫描。
    fn candidates(&self, indexes: &S) -> Option<Vec<I>> {
        self.candidates_inner(indexes)
    }
}
impl<M: ?Sized, L, R, I: Copy + Eq + Hash, S> ExecuteQuery<M, I, S> for Or<L, R>
where
    L: Evaluate<M, I, S>,
    R: Evaluate<M, I, S>,
{
    /// # 用途
    /// self 为过滤，rows 为有效记录，indexes 为同图状态；精确复核并去重，无序返回。
    /// 不修改状态；当前执行入口尚未实现。
    fn execute<'a>(&self, rows: impl Iterator<Item = (I, &'a M)>, indexes: &S) -> Vec<I>
    where
        M: 'a,
    {
        // 设计已确认：公共执行流程见 <All<M> as ExecuteQuery<M, I, S>>::execute。
        // 差异：仅在两侧候选都完整时取并集，否则扫描；复核任一侧匹配即保留。
        self.execute_inner(rows, indexes)
    }
}
impl<K: PropertyKey, Q, I: Copy + Eq + Hash, S> ExecuteQuery<K::Model, I, S> for Ordered<Q, K>
where
    K::Value: Ord,
    Q: Evaluate<K::Model, I, S>,
    S: FieldLookup<K, I>,
{
    /// # 用途
    /// self 为完整排序条件；rows/indexes 同一稳定图状态；过滤后按字段方向排序。
    /// 无启用排序索引则扫描后排序；缺少该变体字段排除，同值顺序任意，不修改状态。
    fn execute<'a>(&self, rows: impl Iterator<Item = (I, &'a K::Model)>, indexes: &S) -> Vec<I>
    where
        K::Model: 'a,
    {
        // 设计已确认：过滤候选复核 -> 排除排序字段缺失 -> 排序索引或扫描排序 -> 完整身份。
        self.execute_inner(rows, indexes)
    }
}
