//! 条件执行配对入口，尚未实现；不提供假候选或空结果。
pub(super) trait ExecutionInner {
    fn matches_inner<M: ?Sized>(&self, _: &M) -> bool {
        todo!("尚未实现结构条件复核")
    }
    fn candidates_inner<I, S>(&self, _: &S) -> Option<Vec<I>> {
        todo!("尚未实现索引候选选择")
    }
    fn execute_inner<'a, M: ?Sized + 'a, I, S>(
        &self,
        _: impl Iterator<Item = (I, &'a M)>,
        _: &S,
    ) -> Vec<I> {
        todo!("尚未实现完整条件执行")
    }
}
impl<T> ExecutionInner for T {}
