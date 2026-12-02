//! 固定视图上的关联子查询组合，包括恢复父位置的 detour。
use super::*;

pub(super) fn detour<'g, G, T, F, S>(upstream: T, build: F) -> Detour<'g, G, T, F, S>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal<Position = crate::NodePosition<G::NodeId>> + TraversalView<'g, Graph = G>,
    S: Traversal<Error = T::Error> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<crate::NodePosition<G::NodeId>, T::Context>) -> S,
{
    Detour {
        view: upstream.view(),
        active: Some((upstream, build)),
        child: None,
    }
}
impl<'g, G, T, F, S> Detour<'g, G, T, F, S>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal<Position = crate::NodePosition<G::NodeId>> + TraversalView<'g, Graph = G>,
    S: Traversal<Error = T::Error> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<crate::NodePosition<G::NodeId>, T::Context>) -> S,
{
    pub(super) fn detour_next_inner(
        &mut self,
    ) -> Result<Option<Traverser<crate::NodePosition<G::NodeId>, S::Context>>, T::Error> {
        loop {
            if let Some((parent, child)) = &mut self.child {
                match child.next() {
                    Ok(Some(item)) => {
                        return Ok(Some(Traverser {
                            position: *parent,
                            context: item.context,
                        }))
                    }
                    Ok(None) => self.child = None,
                    Err(error) => {
                        self.child = None;
                        self.active = None;
                        return Err(error);
                    }
                }
            }
            let Some((upstream, build)) = &mut self.active else {
                return Ok(None);
            };
            match upstream.next() {
                Ok(Some(item)) => self.child = Some((item.position, build(self.view, item))),
                terminal => {
                    self.active = None;
                    return terminal.map(|_| None);
                }
            }
        }
    }
}

pub(super) fn async_detour<'g, G, T, F, S>(upstream: T, build: F) -> Detour<'g, G, T, F, S>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal<Position = crate::NodePosition<G::NodeId>> + TraversalView<'g, Graph = G>,
    S: AsyncTraversal<Error = T::Error> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<crate::NodePosition<G::NodeId>, T::Context>) -> S + Send,
    G::NodeId: Send,
{
    Detour {
        view: upstream.view(),
        active: Some((upstream, build)),
        child: None,
    }
}
impl<'g, G, T, F, S> Detour<'g, G, T, F, S>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal<Position = crate::NodePosition<G::NodeId>> + TraversalView<'g, Graph = G>,
    S: AsyncTraversal<Error = T::Error> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<crate::NodePosition<G::NodeId>, T::Context>) -> S + Send,
    G::NodeId: Send,
{
    pub(super) async fn async_detour_next_inner(
        &mut self,
    ) -> Result<Option<Traverser<crate::NodePosition<G::NodeId>, S::Context>>, T::Error> {
        loop {
            if let Some((parent, child)) = &mut self.child {
                match child.next().await {
                    Ok(Some(item)) => {
                        return Ok(Some(Traverser {
                            position: *parent,
                            context: item.context,
                        }))
                    }
                    Ok(None) => self.child = None,
                    Err(error) => {
                        self.child = None;
                        self.active = None;
                        return Err(error);
                    }
                }
            }
            let Some((upstream, build)) = &mut self.active else {
                return Ok(None);
            };
            match upstream.next().await {
                Ok(Some(item)) => self.child = Some((item.position, build(self.view, item))),
                terminal => {
                    self.active = None;
                    return terminal.map(|_| None);
                }
            }
        }
    }
}
pub(super) fn where_exists<'g, G, T, F, S>(
    upstream: T,
    build: F,
) -> Exists<'g, G, T, F, S, T::Position, T::Context>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
    S: Traversal<Error = T::Error> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> S,
    T::Position: Clone,
    T::Context: Clone,
{
    Exists {
        view: upstream.view(),
        active: Some((upstream, build)),
        checking: None,
        keep_matches: true,
    }
}
pub(super) fn where_not_exists<'g, G, T, F, S>(
    upstream: T,
    build: F,
) -> Exists<'g, G, T, F, S, T::Position, T::Context>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
    S: Traversal<Error = T::Error> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> S,
    T::Position: Clone,
    T::Context: Clone,
{
    Exists {
        view: upstream.view(),
        active: Some((upstream, build)),
        checking: None,
        keep_matches: false,
    }
}
pub(super) fn flat_map<'g, G, T, F, S>(upstream: T, build: F) -> FlatMap<'g, G, T, F, S>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
    S: Traversal<Error = T::Error> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> S,
{
    FlatMap {
        view: upstream.view(),
        active: Some((upstream, build)),
        child: None,
    }
}
impl<'g, G, T, F, S> Exists<'g, G, T, F, S, T::Position, T::Context>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
    S: Traversal<Error = T::Error> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> S,
    T::Position: Clone,
    T::Context: Clone,
{
    pub(super) fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<T::Position, T::Context>>, T::Error> {
        loop {
            if let Some((_, child)) = &mut self.checking {
                let matched = child.next();
                let (item, _) = self.checking.take().expect("active existence check");
                match matched {
                    Ok(result) if result.is_some() == self.keep_matches => return Ok(Some(item)),
                    Ok(_) => continue,
                    Err(error) => {
                        self.active = None;
                        return Err(error);
                    }
                }
            }
            let Some((upstream, build)) = &mut self.active else {
                return Ok(None);
            };
            match upstream.next() {
                Ok(Some(item)) => {
                    let child = build(self.view, item.clone());
                    self.checking = Some((item, child));
                }
                terminal => {
                    self.active = None;
                    return terminal;
                }
            }
        }
    }
}
impl<'g, G, T, F, S> FlatMap<'g, G, T, F, S>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
    S: Traversal<Error = T::Error> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> S,
{
    pub(super) fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<S::Position, S::Context>>, T::Error> {
        loop {
            if let Some(child) = &mut self.child {
                match child.next() {
                    Ok(Some(item)) => return Ok(Some(item)),
                    Ok(None) => self.child = None,
                    Err(error) => {
                        self.child = None;
                        self.active = None;
                        return Err(error);
                    }
                }
            }
            let Some((upstream, build)) = &mut self.active else {
                return Ok(None);
            };
            match upstream.next() {
                Ok(Some(item)) => self.child = Some(build(self.view, item)),
                terminal => {
                    self.active = None;
                    return terminal.map(|_| None);
                }
            }
        }
    }
}
pub(super) fn async_where_exists<'g, G, T, F, S>(
    upstream: T,
    build: F,
) -> Exists<'g, G, T, F, S, T::Position, T::Context>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    S: AsyncTraversal<Error = T::Error> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> S + Send,
    T::Position: Clone,
    T::Context: Clone,
{
    Exists {
        view: upstream.view(),
        active: Some((upstream, build)),
        checking: None,
        keep_matches: true,
    }
}
pub(super) fn async_where_not_exists<'g, G, T, F, S>(
    upstream: T,
    build: F,
) -> Exists<'g, G, T, F, S, T::Position, T::Context>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    S: AsyncTraversal<Error = T::Error> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> S + Send,
    T::Position: Clone,
    T::Context: Clone,
{
    Exists {
        view: upstream.view(),
        active: Some((upstream, build)),
        checking: None,
        keep_matches: false,
    }
}
pub(super) fn async_flat_map<'g, G, T, F, S>(upstream: T, build: F) -> FlatMap<'g, G, T, F, S>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    S: AsyncTraversal<Error = T::Error> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> S + Send,
{
    FlatMap {
        view: upstream.view(),
        active: Some((upstream, build)),
        child: None,
    }
}
impl<'g, G, T, F, S> Exists<'g, G, T, F, S, T::Position, T::Context>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    S: AsyncTraversal<Error = T::Error> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> S + Send,
    T::Position: Clone,
    T::Context: Clone,
{
    pub(super) async fn async_next_inner(
        &mut self,
    ) -> Result<Option<Traverser<T::Position, T::Context>>, T::Error> {
        loop {
            if let Some((_, child)) = &mut self.checking {
                let matched = child.next().await;
                let (item, _) = self.checking.take().expect("active existence check");
                match matched {
                    Ok(result) if result.is_some() == self.keep_matches => return Ok(Some(item)),
                    Ok(_) => continue,
                    Err(error) => {
                        self.active = None;
                        return Err(error);
                    }
                }
            }
            let Some((upstream, build)) = &mut self.active else {
                return Ok(None);
            };
            match upstream.next().await {
                Ok(Some(item)) => {
                    let child = build(self.view, item.clone());
                    self.checking = Some((item, child));
                }
                terminal => {
                    self.active = None;
                    return terminal;
                }
            }
        }
    }
}
impl<'g, G, T, F, S> FlatMap<'g, G, T, F, S>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    S: AsyncTraversal<Error = T::Error> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> S + Send,
{
    pub(super) async fn async_next_inner(
        &mut self,
    ) -> Result<Option<Traverser<S::Position, S::Context>>, T::Error> {
        loop {
            if let Some(child) = &mut self.child {
                match child.next().await {
                    Ok(Some(item)) => return Ok(Some(item)),
                    Ok(None) => self.child = None,
                    Err(error) => {
                        self.child = None;
                        self.active = None;
                        return Err(error);
                    }
                }
            }
            let Some((upstream, build)) = &mut self.active else {
                return Ok(None);
            };
            match upstream.next().await {
                Ok(Some(item)) => self.child = Some(build(self.view, item)),
                terminal => {
                    self.active = None;
                    return terminal.map(|_| None);
                }
            }
        }
    }
}
