//! TODO：实现稳定内存视图、零邻接物化游标及节点访问。
use super::{SparseAsyncNeighbors, SparseAsyncRead};
use crate::{SparseGraph, SparseNodeId};
use graph_core::{AsyncNodeAccess, AsyncOutNeighbors};
use std::convert::Infallible;

impl<'g, N: Sync, E: Sync> SparseAsyncRead<'g, N, E> {
    pub(super) fn new_inner(_: &'g SparseGraph<N, E>) -> Self {
        todo!("编号：T1，尚未实现， 实现稳定读取视图构造")
    }
}
impl<'a, N: Sync + 'a, E: Sync + 'a> SparseAsyncNeighbors<'a, N, E> {
    pub(super) async fn next_inner(&mut self) -> Result<Option<SparseNodeId>, Infallible> {
        todo!("编号：T2，尚未实现， 实现同步就绪的出邻接推进")
    }
}
impl<N: Sync, E: Sync> SparseAsyncRead<'_, N, E> {
    pub(super) async fn out_neighbors_inner(
        &self,
        _: SparseNodeId,
    ) -> Result<<Self as AsyncOutNeighbors>::Cursor<'_>, Infallible> {
        todo!("编号：T3，尚未实现， 实现借用式出邻接游标创建")
    }
    pub(super) async fn node_inner(
        &self,
        _: SparseNodeId,
    ) -> Result<Option<<Self as AsyncNodeAccess>::NodeRef<'_>>, Infallible> {
        todo!("编号：T4，尚未实现， 实现异步节点访问适配")
    }
}
