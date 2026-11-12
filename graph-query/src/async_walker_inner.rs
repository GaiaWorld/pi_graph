//! 异步 Walker 设计桩，尚未实现；禁止以编译成功当作行为验收。
use super::{AsyncBfs, AsyncDfs};
use graph_core::AsyncOutNeighbors;

impl<'g, G: AsyncOutNeighbors + ?Sized> AsyncBfs<'g, G>
where
    G::NodeId: Send,
{
    pub(super) fn bfs_new_inner(view: &'g G, start: G::NodeId) -> Self {
        bfs_new(view, start)
    }
}
impl<'g, G: AsyncOutNeighbors + ?Sized> AsyncDfs<'g, G>
where
    G::NodeId: Send,
{
    pub(super) fn dfs_new_inner(view: &'g G, start: G::NodeId) -> Self {
        dfs_new(view, start)
    }
}

pub(super) fn bfs_new<G>(_: &G, _: G::NodeId) -> AsyncBfs<'_, G>
where
    G: AsyncOutNeighbors + ?Sized,
    G::NodeId: Send,
{
    todo!("尚未实现异步 BFS 初始化")
}

impl<G> AsyncBfs<'_, G>
where
    G: AsyncOutNeighbors + ?Sized,
    G::NodeId: Send,
{
    pub(super) async fn bfs_next_inner(&mut self) -> Result<Option<G::NodeId>, G::Error> {
        todo!("尚未实现异步 BFS 推进")
    }
}

pub(super) fn dfs_new<G>(_: &G, _: G::NodeId) -> AsyncDfs<'_, G>
where
    G: AsyncOutNeighbors + ?Sized,
    G::NodeId: Send,
{
    todo!("尚未实现异步 DFS 初始化")
}

impl<G> AsyncDfs<'_, G>
where
    G: AsyncOutNeighbors + ?Sized,
    G::NodeId: Send,
{
    pub(super) async fn dfs_next_inner(&mut self) -> Result<Option<G::NodeId>, G::Error> {
        todo!("尚未实现异步 DFS 推进")
    }
}
