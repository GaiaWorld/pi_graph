//! 有界前序展开与剪枝。
use super::*;

impl<'g, G, T, F, D, S, P, C> Expand<'g, G, T, F, D, S, P, C>
where
    G: GraphBase + ?Sized,
    F: FnMut(&'g G, Traverser<P, C>) -> S,
    D: FnMut(&P, &C, usize) -> ExpandControl,
    P: Clone,
    C: Clone,
{
    fn finish(&mut self) {
        self.frames.clear();
        self.candidate = None;
        self.descend = None;
        self.active = None;
    }

    fn decide_candidate(&mut self) -> Option<Traverser<P, C>> {
        let (item, depth) = self.candidate.take()?;
        let (_, _, decide) = self
            .active
            .as_mut()
            .expect("candidate requires active expansion");
        match decide(&item.position, &item.context, depth) {
            ExpandControl::Stop { emit } => {
                self.finish();
                emit.then_some(item)
            }
            ExpandControl::Continue { emit, descend } => {
                if descend && depth < self.max_hops {
                    if emit {
                        self.descend = Some((item.clone(), depth + 1));
                    } else {
                        self.descend = Some((item, depth + 1));
                        return None;
                    }
                }
                emit.then_some(item)
            }
        }
    }

    fn open_descendant(&mut self) {
        if let Some((item, depth)) = self.descend.take() {
            let (_, build, _) = self
                .active
                .as_mut()
                .expect("descent requires active expansion");
            self.frames.push(ExpandFrame {
                child: build(self.view, item),
                depth,
            });
        }
    }
}

pub(super) fn expand<'g, G, T, F, D, S>(
    upstream: T,
    max_hops: usize,
    build: F,
    decide: D,
) -> Expand<'g, G, T, F, D, S, T::Position, T::Context>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
    T::Position: Clone,
    T::Context: Clone,
    S: Traversal<Position = T::Position, Context = T::Context, Error = T::Error>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> S,
    D: FnMut(&T::Position, &T::Context, usize) -> ExpandControl,
{
    Expand {
        view: upstream.view(),
        active: Some((upstream, build, decide)),
        frames: Vec::new(),
        candidate: None,
        descend: None,
        max_hops,
    }
}
impl<'g, G, T, F, D, S> Expand<'g, G, T, F, D, S, T::Position, T::Context>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
    T::Position: Clone,
    T::Context: Clone,
    S: Traversal<Position = T::Position, Context = T::Context, Error = T::Error>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> S,
    D: FnMut(&T::Position, &T::Context, usize) -> ExpandControl,
{
    pub(super) fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<T::Position, T::Context>>, T::Error> {
        loop {
            if let Some(item) = self.decide_candidate() {
                return Ok(Some(item));
            }
            self.open_descendant();
            let (result, depth) = if let Some(frame) = self.frames.last_mut() {
                (frame.child.next(), frame.depth)
            } else if let Some((upstream, _, _)) = &mut self.active {
                (upstream.next(), 0)
            } else {
                return Ok(None);
            };
            match result {
                Ok(Some(item)) => self.candidate = Some((item, depth)),
                Ok(None) if self.frames.pop().is_some() => {}
                Ok(None) => {
                    self.finish();
                    return Ok(None);
                }
                Err(error) => {
                    self.finish();
                    return Err(error);
                }
            }
        }
    }
}
pub(super) fn async_expand<'g, G, T, F, D, S>(
    upstream: T,
    max_hops: usize,
    build: F,
    decide: D,
) -> Expand<'g, G, T, F, D, S, T::Position, T::Context>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    T::Position: Clone,
    T::Context: Clone,
    S: AsyncTraversal<Position = T::Position, Context = T::Context, Error = T::Error>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> S + Send,
    D: FnMut(&T::Position, &T::Context, usize) -> ExpandControl + Send,
{
    Expand {
        view: upstream.view(),
        active: Some((upstream, build, decide)),
        frames: Vec::new(),
        candidate: None,
        descend: None,
        max_hops,
    }
}
impl<'g, G, T, F, D, S> Expand<'g, G, T, F, D, S, T::Position, T::Context>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    T::Position: Clone,
    T::Context: Clone,
    S: AsyncTraversal<Position = T::Position, Context = T::Context, Error = T::Error>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> S + Send,
    D: FnMut(&T::Position, &T::Context, usize) -> ExpandControl + Send,
{
    pub(super) async fn async_next_inner(
        &mut self,
    ) -> Result<Option<Traverser<T::Position, T::Context>>, T::Error> {
        loop {
            if let Some(item) = self.decide_candidate() {
                return Ok(Some(item));
            }
            self.open_descendant();
            let (result, depth) = if let Some(frame) = self.frames.last_mut() {
                (frame.child.next().await, frame.depth)
            } else if let Some((upstream, _, _)) = &mut self.active {
                (upstream.next().await, 0)
            } else {
                return Ok(None);
            };
            match result {
                Ok(Some(item)) => self.candidate = Some((item, depth)),
                Ok(None) if self.frames.pop().is_some() => {}
                Ok(None) => {
                    self.finish();
                    return Ok(None);
                }
                Err(error) => {
                    self.finish();
                    return Err(error);
                }
            }
        }
    }
}
