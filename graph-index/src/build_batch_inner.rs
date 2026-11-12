//! 批次本地进度访问，不进行验证、持久化或异步读取。
use super::{BatchProgress, EdgeIndexBatch, NodeIndexBatch};
use graph_core::GraphBase;

impl<G: GraphBase + ?Sized, M, B, P> NodeIndexBatch<G, M, B, P> {
    pub(super) fn progress_inner(&self) -> &BatchProgress<B, P> {
        &self.progress
    }
}

impl<G: GraphBase + ?Sized, M, B, P> EdgeIndexBatch<G, M, B, P> {
    pub(super) fn progress_inner(&self) -> &BatchProgress<B, P> {
        &self.progress
    }
}
