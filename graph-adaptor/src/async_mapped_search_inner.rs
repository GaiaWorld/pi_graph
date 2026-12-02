//! 异步映射值扫描配对设计桩。

impl<O, I, E> AsyncMappedAdjacentCandidates<O, I, E>
where
    O: AsyncCursor<Item = E>,
    I: AsyncCursor<Item = E>,
    E: Copy + Eq + std::hash::Hash + Send,
{
    pub(super) async fn next_inner(
        &mut self,
    ) -> Result<Option<E>, AdjacentCandidateError<O::Error, I::Error>> {
        loop {
            let result = if let Some(cursor) = self.outgoing.as_mut() {
                match cursor.next().await {
                    Ok(None) => {
                        self.outgoing = None;
                        continue;
                    }
                    result => result.map_err(AdjacentCandidateError::Outgoing),
                }
            } else if let Some(cursor) = self.incoming.as_mut() {
                cursor
                    .next()
                    .await
                    .map_err(AdjacentCandidateError::Incoming)
            } else {
                Ok(None)
            };
            match result {
                Ok(Some(id)) if self.seen.as_mut().is_none_or(|seen| seen.insert(id)) => {
                    return Ok(Some(id))
                }
                Ok(Some(_)) => {}
                terminal => {
                    self.outgoing = None;
                    self.incoming = None;
                    self.seen = None;
                    return terminal;
                }
            }
        }
    }
}
impl<G: GraphBase, F> MapNodes<G, F> {
    pub(super) fn mapped_async_search_adjacent_inner<'a, Q>(
        &'a self,
        _anchor: G::NodeId,
        _direction: EdgeDirection,
        _query: &'a Q,
    ) -> impl Future<
        Output = Result<
            <Self as AsyncAdjacentEdgeSearch<Q>>::Cursor<'a>,
            <Self as AsyncAdjacentEdgeSearch<Q>>::Error,
        >,
    > + Send
           + 'a
    where
        G: GraphBase,
        MapNodes<G, F>: AsyncOutEdges
            + AsyncInEdges
            + AsyncEdgeAccess
            + GraphBase<NodeId = G::NodeId, EdgeId = G::EdgeId>,
        G::EdgeId: Send,
        G::NodeId: Send,
        Q: Fn(&<MapNodes<G, F> as AsyncEdgeAccess>::Edge) -> bool + Sync + ?Sized,
        Q: 'a,
    {
        async move {
            let outgoing = if matches!(_direction, EdgeDirection::Outgoing | EdgeDirection::Both) {
                Some(self.out_edges(_anchor).await.map_err(|e| {
                    AsyncMappedSearchError::Candidate(AdjacentCandidateError::Outgoing(e))
                })?)
            } else {
                None
            };
            let incoming = if matches!(_direction, EdgeDirection::Incoming | EdgeDirection::Both) {
                Some(self.in_edges(_anchor).await.map_err(|e| {
                    AsyncMappedSearchError::Candidate(AdjacentCandidateError::Incoming(e))
                })?)
            } else {
                None
            };
            let seen = (_direction == EdgeDirection::Both).then(std::collections::HashSet::new);
            Ok(AsyncMappedEdgeSearch {
                view: self,
                query: _query,
                active: Some(AsyncMappedAdjacentCandidates {
                    outgoing,
                    incoming,
                    seen,
                }),
                step: MappedReadStep::Ready,
            })
        }
    }
}
impl<G: GraphBase, F> MapEdges<G, F> {
    pub(super) fn mapped_async_search_adjacent_inner<'a, Q>(
        &'a self,
        _anchor: G::NodeId,
        _direction: EdgeDirection,
        _query: &'a Q,
    ) -> impl Future<
        Output = Result<
            <Self as AsyncAdjacentEdgeSearch<Q>>::Cursor<'a>,
            <Self as AsyncAdjacentEdgeSearch<Q>>::Error,
        >,
    > + Send
           + 'a
    where
        G: GraphBase,
        MapEdges<G, F>: AsyncOutEdges
            + AsyncInEdges
            + AsyncEdgeAccess
            + GraphBase<NodeId = G::NodeId, EdgeId = G::EdgeId>,
        G::EdgeId: Send,
        G::NodeId: Send,
        Q: Fn(&<MapEdges<G, F> as AsyncEdgeAccess>::Edge) -> bool + Sync + ?Sized,
        Q: 'a,
    {
        async move {
            let outgoing = if matches!(_direction, EdgeDirection::Outgoing | EdgeDirection::Both) {
                Some(self.out_edges(_anchor).await.map_err(|e| {
                    AsyncMappedSearchError::Candidate(AdjacentCandidateError::Outgoing(e))
                })?)
            } else {
                None
            };
            let incoming = if matches!(_direction, EdgeDirection::Incoming | EdgeDirection::Both) {
                Some(self.in_edges(_anchor).await.map_err(|e| {
                    AsyncMappedSearchError::Candidate(AdjacentCandidateError::Incoming(e))
                })?)
            } else {
                None
            };
            let seen = (_direction == EdgeDirection::Both).then(std::collections::HashSet::new);
            Ok(AsyncMappedEdgeSearch {
                view: self,
                query: _query,
                active: Some(AsyncMappedAdjacentCandidates {
                    outgoing,
                    incoming,
                    seen,
                }),
                step: MappedReadStep::Ready,
            })
        }
    }
}
use super::*;
impl<'a, V, R, Q> AsyncMappedNodeSearch<'a, V, R, Q>
where
    V: AsyncNodeAccess,
    R: AsyncCursor<Item = V::NodeId>,
    V::NodeId: Send,
    Q: Fn(&V::Node) -> bool + Sync + ?Sized,
{
    pub(super) async fn next_inner(
        &mut self,
    ) -> Result<Option<V::NodeId>, AsyncMappedSearchError<R::Error, V::Error, V::NodeId>> {
        loop {
            match &mut self.step {
                MappedReadStep::Finished => return Ok(None),
                MappedReadStep::Ready => {
                    let Some(cursor) = self.active.as_mut() else {
                        self.step = MappedReadStep::Finished;
                        return Ok(None);
                    };
                    match cursor.next().await {
                        Ok(Some(id)) => {
                            self.step = MappedReadStep::Reading {
                                id,
                                pending: Box::pin(self.view.node(id)),
                            }
                        }
                        terminal => {
                            self.active = None;
                            self.step = MappedReadStep::Finished;
                            return terminal.map_err(AsyncMappedSearchError::Candidate);
                        }
                    }
                }
                MappedReadStep::Reading { id, pending } => {
                    let read = pending.as_mut().await;
                    let id = *id;
                    self.step = MappedReadStep::Ready;
                    let error = match read {
                        Ok(Some(value)) => {
                            if (self.query)(NodeRef::weight(&value)) {
                                return Ok(Some(id));
                            }
                            continue;
                        }
                        Ok(None) => AsyncMappedSearchError::Missing(id),
                        Err(error) => AsyncMappedSearchError::Read(error),
                    };
                    self.active = None;
                    self.step = MappedReadStep::Finished;
                    return Err(error);
                }
            }
        }
    }
}
impl<G: GraphBase, F> MapNodes<G, F> {
    pub(super) fn mapped_async_search_nodes_inner<'a, Q>(
        &'a self,
        _query: &'a Q,
    ) -> impl Future<
        Output = Result<
            <Self as AsyncNodeSearch<Q>>::Cursor<'a>,
            <Self as AsyncNodeSearch<Q>>::Error,
        >,
    > + Send
           + 'a
    where
        G: GraphBase,
        MapNodes<G, F>:
            AsyncNodeIds + AsyncNodeAccess + GraphBase<NodeId = G::NodeId, EdgeId = G::EdgeId>,
        G::NodeId: Send,
        Q: Fn(&<MapNodes<G, F> as AsyncNodeAccess>::Node) -> bool + Sync + ?Sized,
        Q: 'a,
    {
        let pending = self.node_ids();
        async move {
            let active = Some(pending.await.map_err(AsyncMappedSearchError::Candidate)?);
            Ok(AsyncMappedNodeSearch {
                view: self,
                query: _query,
                active,
                step: MappedReadStep::Ready,
            })
        }
    }
}
impl<G: GraphBase, F> MapEdges<G, F> {
    pub(super) fn mapped_async_search_nodes_inner<'a, Q>(
        &'a self,
        _query: &'a Q,
    ) -> impl Future<
        Output = Result<
            <Self as AsyncNodeSearch<Q>>::Cursor<'a>,
            <Self as AsyncNodeSearch<Q>>::Error,
        >,
    > + Send
           + 'a
    where
        G: GraphBase,
        MapEdges<G, F>:
            AsyncNodeIds + AsyncNodeAccess + GraphBase<NodeId = G::NodeId, EdgeId = G::EdgeId>,
        G::NodeId: Send,
        Q: Fn(&<MapEdges<G, F> as AsyncNodeAccess>::Node) -> bool + Sync + ?Sized,
        Q: 'a,
    {
        let pending = self.node_ids();
        async move {
            let active = Some(pending.await.map_err(AsyncMappedSearchError::Candidate)?);
            Ok(AsyncMappedNodeSearch {
                view: self,
                query: _query,
                active,
                step: MappedReadStep::Ready,
            })
        }
    }
}
impl<'a, V, R, Q> AsyncMappedEdgeSearch<'a, V, R, Q>
where
    V: AsyncEdgeAccess,
    R: AsyncCursor<Item = V::EdgeId>,
    V::EdgeId: Send,
    Q: Fn(&V::Edge) -> bool + Sync + ?Sized,
{
    pub(super) async fn next_inner(
        &mut self,
    ) -> Result<Option<V::EdgeId>, AsyncMappedSearchError<R::Error, V::Error, V::EdgeId>> {
        loop {
            match &mut self.step {
                MappedReadStep::Finished => return Ok(None),
                MappedReadStep::Ready => {
                    let Some(cursor) = self.active.as_mut() else {
                        self.step = MappedReadStep::Finished;
                        return Ok(None);
                    };
                    match cursor.next().await {
                        Ok(Some(id)) => {
                            self.step = MappedReadStep::Reading {
                                id,
                                pending: Box::pin(self.view.edge(id)),
                            }
                        }
                        terminal => {
                            self.active = None;
                            self.step = MappedReadStep::Finished;
                            return terminal.map_err(AsyncMappedSearchError::Candidate);
                        }
                    }
                }
                MappedReadStep::Reading { id, pending } => {
                    let read = pending.as_mut().await;
                    let id = *id;
                    self.step = MappedReadStep::Ready;
                    let error = match read {
                        Ok(Some(value)) => {
                            if (self.query)(EdgeRef::weight(&value)) {
                                return Ok(Some(id));
                            }
                            continue;
                        }
                        Ok(None) => AsyncMappedSearchError::Missing(id),
                        Err(error) => AsyncMappedSearchError::Read(error),
                    };
                    self.active = None;
                    self.step = MappedReadStep::Finished;
                    return Err(error);
                }
            }
        }
    }
}
impl<G: GraphBase, F> MapNodes<G, F> {
    pub(super) fn mapped_async_search_edges_inner<'a, Q>(
        &'a self,
        _query: &'a Q,
    ) -> impl Future<
        Output = Result<
            <Self as AsyncEdgeSearch<Q>>::Cursor<'a>,
            <Self as AsyncEdgeSearch<Q>>::Error,
        >,
    > + Send
           + 'a
    where
        G: GraphBase,
        MapNodes<G, F>:
            AsyncEdgeIds + AsyncEdgeAccess + GraphBase<NodeId = G::NodeId, EdgeId = G::EdgeId>,
        G::EdgeId: Send,
        Q: Fn(&<MapNodes<G, F> as AsyncEdgeAccess>::Edge) -> bool + Sync + ?Sized,
        Q: 'a,
    {
        let pending = self.edge_ids();
        async move {
            let active = Some(pending.await.map_err(AsyncMappedSearchError::Candidate)?);
            Ok(AsyncMappedEdgeSearch {
                view: self,
                query: _query,
                active,
                step: MappedReadStep::Ready,
            })
        }
    }
}
impl<G: GraphBase, F> MapEdges<G, F> {
    pub(super) fn mapped_async_search_edges_inner<'a, Q>(
        &'a self,
        _query: &'a Q,
    ) -> impl Future<
        Output = Result<
            <Self as AsyncEdgeSearch<Q>>::Cursor<'a>,
            <Self as AsyncEdgeSearch<Q>>::Error,
        >,
    > + Send
           + 'a
    where
        G: GraphBase,
        MapEdges<G, F>:
            AsyncEdgeIds + AsyncEdgeAccess + GraphBase<NodeId = G::NodeId, EdgeId = G::EdgeId>,
        G::EdgeId: Send,
        Q: Fn(&<MapEdges<G, F> as AsyncEdgeAccess>::Edge) -> bool + Sync + ?Sized,
        Q: 'a,
    {
        let pending = self.edge_ids();
        async move {
            let active = Some(pending.await.map_err(AsyncMappedSearchError::Candidate)?);
            Ok(AsyncMappedEdgeSearch {
                view: self,
                query: _query,
                active,
                step: MappedReadStep::Ready,
            })
        }
    }
}
