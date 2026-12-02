//! 异步 Walker 的初始化与可恢复推进。
use super::{AsyncBfs, AsyncDfs, BfsStep, DfsFrame, DfsStep};
use graph_core::{AsyncCursor, AsyncOutNeighbors};
use std::collections::{HashSet, VecDeque};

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

pub(super) fn bfs_new<G>(view: &G, start: G::NodeId) -> AsyncBfs<'_, G>
where
    G: AsyncOutNeighbors + ?Sized,
    G::NodeId: Send,
{
    AsyncBfs {
        view,
        queue: VecDeque::from([start]),
        visited: HashSet::from([start]),
        step: BfsStep::Idle,
    }
}

impl<G> AsyncBfs<'_, G>
where
    G: AsyncOutNeighbors + ?Sized,
    G::NodeId: Send,
{
    pub(super) async fn bfs_next_inner(&mut self) -> Result<Option<G::NodeId>, G::Error> {
        loop {
            match &mut self.step {
                BfsStep::Idle => {
                    self.step = match self.queue.pop_front() {
                        Some(node) => BfsStep::Opening {
                            node,
                            pending: Box::pin(self.view.out_neighbors(node)),
                        },
                        None => BfsStep::Finished,
                    };
                }
                BfsStep::Opening { node, pending } => match pending.as_mut().await {
                    Ok(cursor) => {
                        self.step = BfsStep::Reading {
                            node: *node,
                            cursor,
                        }
                    }
                    Err(error) => {
                        self.step = BfsStep::Finished;
                        return Err(error);
                    }
                },
                BfsStep::Reading { node, cursor } => match cursor.next().await {
                    Ok(Some(neighbor)) => {
                        if self.visited.insert(neighbor) {
                            self.queue.push_back(neighbor);
                        }
                    }
                    Ok(None) => {
                        let node = *node;
                        self.step = BfsStep::Idle;
                        return Ok(Some(node));
                    }
                    Err(error) => {
                        self.step = BfsStep::Finished;
                        return Err(error);
                    }
                },
                BfsStep::Finished => return Ok(None),
            }
        }
    }
}

pub(super) fn dfs_new<G>(view: &G, start: G::NodeId) -> AsyncDfs<'_, G>
where
    G: AsyncOutNeighbors + ?Sized,
    G::NodeId: Send,
{
    AsyncDfs {
        view,
        frames: Vec::new(),
        visited: HashSet::from([start]),
        step: DfsStep::Discovered { node: start },
    }
}

impl<G> AsyncDfs<'_, G>
where
    G: AsyncOutNeighbors + ?Sized,
    G::NodeId: Send,
{
    pub(super) async fn dfs_next_inner(&mut self) -> Result<Option<G::NodeId>, G::Error> {
        loop {
            match &mut self.step {
                DfsStep::Discovered { node } => {
                    self.step = DfsStep::Opening {
                        node: *node,
                        pending: Box::pin(self.view.out_neighbors(*node)),
                    };
                }
                DfsStep::Opening { node, pending } => match pending.as_mut().await {
                    Ok(cursor) => {
                        let frame = DfsFrame {
                            node: *node,
                            cursor,
                        };
                        let delivered = frame.node;
                        self.frames.push(frame);
                        self.step = DfsStep::Descending;
                        return Ok(Some(delivered));
                    }
                    Err(error) => {
                        self.step = DfsStep::Finished;
                        self.frames.clear();
                        return Err(error);
                    }
                },
                DfsStep::Descending => {
                    let Some(frame) = self.frames.last_mut() else {
                        self.step = DfsStep::Finished;
                        return Ok(None);
                    };
                    match frame.cursor.next().await {
                        Ok(Some(node)) => {
                            if self.visited.insert(node) {
                                self.step = DfsStep::Discovered { node };
                            }
                        }
                        Ok(None) => {
                            self.frames.pop();
                        }
                        Err(error) => {
                            self.step = DfsStep::Finished;
                            self.frames.clear();
                            return Err(error);
                        }
                    }
                }
                DfsStep::Finished => return Ok(None),
            }
        }
    }
}
