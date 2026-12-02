use graph_core::{
    AdjacentEdgeSearch, AsyncAdjacentEdgeSearch, AsyncCursor, EdgeDirection, EdgeSearch,
    GraphInsert, NodeSearch, PropertyKey, PropertyReplace,
};
use graph_index::{
    EdgeIndexes, FieldLookup, IndexedAsyncRead, IndexedGraph, ModelIndexes, NodeIndexes,
    PredicateExt, PrepareField, PropertyQueryExt, SchemaError, SortDirection,
};
use graph_storage::{SparseEdgeId, SparseGraph, SparseNodeId};
use std::{
    collections::{BTreeMap, HashSet},
    future::Future,
    hash::Hash,
    ops::Bound,
    task::{Context, Poll, Waker},
};

// ANCHOR: index_field_key
#[derive(Clone, Copy)]
struct Score;
impl PropertyKey for Score {
    type Model = Option<i32>;
    type Value = i32;
    fn read<'a>(&self, row: &'a Self::Model) -> Option<&'a i32> {
        row.as_ref()
    }
}
impl PropertyReplace for Score {
    fn replace(&self, row: &mut Self::Model, value: i32) -> Result<i32, i32> {
        row.as_mut()
            .map(|old| std::mem::replace(old, value))
            .ok_or(value)
    }
}
// ANCHOR_END: index_field_key
struct Scores<I>(BTreeMap<i32, HashSet<I>>);
impl<I: Copy + Eq + Hash> ModelIndexes<Option<i32>, I> for Scores<I> {
    type Config = ();
    type Addition = Option<i32>;
    type Change = (I, Option<i32>);
    fn validate(_: &()) -> Result<(), SchemaError> {
        Ok(())
    }
    fn empty(_: &()) -> Result<Self, SchemaError> {
        Ok(Self(BTreeMap::new()))
    }
    fn add(&mut self, id: I, row: &Option<i32>) {
        self.add_prepared(id, *row);
    }
    fn prepare_add(&self, row: &Option<i32>) -> Self::Addition {
        *row
    }
    fn add_prepared(&mut self, id: I, score: Self::Addition) {
        if let Some(score) = score {
            self.0.entry(score).or_default().insert(id);
        }
    }
    fn prepare_remove(&self, id: I, row: &Option<i32>) -> Self::Change {
        (id, *row)
    }
    fn remove_prepared(&mut self, (id, score): Self::Change) {
        if let Some(score) = score {
            self.0.get_mut(&score).unwrap().remove(&id);
        }
    }
}
impl<I: Copy + Eq + Hash> FieldLookup<Score, I> for Scores<I> {
    fn equal(&self, _: &Score, value: &i32) -> Option<Vec<I>> {
        Some(self.0.get(value).into_iter().flatten().copied().collect())
    }
    fn range(&self, _: &Score, lower: &Bound<i32>, upper: &Bound<i32>) -> Option<Vec<I>> {
        Some(
            self.0
                .range((*lower, *upper))
                .flat_map(|(_, ids)| ids.iter().copied())
                .collect(),
        )
    }
    fn ordered(&self, _: &Score, direction: SortDirection) -> Option<Vec<I>> {
        let buckets = self.0.values();
        Some(match direction {
            SortDirection::Ascending => buckets.flatten().copied().collect(),
            SortDirection::Descending => buckets.rev().flatten().copied().collect(),
        })
    }
}
impl<I: Copy + Eq + Hash> PrepareField<Score, I> for Scores<I> {
    type Replacement = (I, i32, i32);
    fn prepare_field(
        &self,
        id: I,
        row: &Option<i32>,
        _: &Score,
        value: &i32,
    ) -> Result<Self::Replacement, SchemaError> {
        Ok((id, row.ok_or(SchemaError::WrongField)?, *value))
    }
    fn commit_field(&mut self, (id, old, new): Self::Replacement) {
        self.remove_prepared((id, Some(old)));
        self.add_prepared(id, Some(new));
    }
}

type Graph = IndexedGraph<
    SparseGraph<Option<i32>, Option<i32>>,
    NodeIndexes<Option<i32>, Scores<SparseNodeId>>,
    EdgeIndexes<Option<i32>, Scores<SparseEdgeId>>,
>;

fn ready<F: Future>(future: F) -> F::Output {
    match std::pin::pin!(future).poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(value) => value,
        Poll::Pending => panic!("in-memory query should be ready"),
    }
}

#[test]
fn indexed_search_composes_identity_translation_reversal_and_visibility() {
    use graph_adaptor::{
        DirectionIndependent, GraphAdaptExt, IdMapping, IdentityIndependent, SelectionIndependent,
    };
    use graph_core::{AsyncEdgeEndpoints, EdgeEndpoints};

    struct Tagged;
    impl<I: Copy + Eq + Hash> IdMapping<I> for Tagged {
        type External = (I, bool);

        fn to_external(&self, id: I) -> Option<Self::External> {
            Some((id, true))
        }

        fn to_internal(&self, (id, tag): Self::External) -> Option<I> {
            tag.then_some(id)
        }
    }

    let mut graph = Graph::new(SparseGraph::new(), (), ()).unwrap();
    let a = graph.insert_node(Some(1)).unwrap();
    let b = graph.insert_node(Some(2)).unwrap();
    let visible = graph.insert_edge(a, b, Some(7)).unwrap();
    let hidden = graph.insert_edge(a, b, Some(7)).unwrap();
    graph.insert_edge(b, a, Some(7)).unwrap();
    graph.insert_edge(a, b, Some(8)).unwrap();
    let condition = Score.eq(7);
    let identity = IdentityIndependent::new(&condition);
    let selection = SelectionIndependent::new(&identity);
    let direction = DirectionIndependent::new(&selection);
    let view = (&graph)
        .map_ids(Tagged, Tagged)
        .filter_edges(|(id, _)| id != hidden)
        .reversed();
    let matches = view
        .search_adjacent_edges((b, true), EdgeDirection::Outgoing, &direction)
        .unwrap();
    assert_eq!(matches.collect::<Vec<_>>(), [(visible, true)]);
    assert_eq!(
        view.endpoints((visible, true)),
        Some(((b, true), (a, true)))
    );
    assert_eq!(view.endpoints((hidden, true)), None);

    let selection = SelectionIndependent::new(&condition);
    let direction = DirectionIndependent::new(&selection);
    let identity = IdentityIndependent::new(&direction);
    let view = IndexedAsyncRead::new(&graph)
        .filter_edges(|id| id != hidden)
        .reversed()
        .map_ids(Tagged, Tagged);
    let mut matches =
        ready(view.search_adjacent_edges((b, true), EdgeDirection::Outgoing, &identity)).unwrap();
    assert_eq!(ready(matches.next()).unwrap(), Some((visible, true)));
    assert_eq!(ready(matches.next()).unwrap(), None);
    assert_eq!(
        ready(view.endpoints((visible, true))).unwrap(),
        Some(((b, true), (a, true)))
    );
    assert_eq!(ready(view.endpoints((hidden, true))).unwrap(), None);
}

#[test]
fn invalid_indexes_reject_all_async_searches_before_execution() {
    use graph_core::{AsyncEdgeSearch, AsyncNodeSearch};
    use graph_index::{ExecuteQuery, IndexState, SyncIndexError};
    use std::panic::{catch_unwind, AssertUnwindSafe};

    struct InterruptedScore;
    impl PropertyKey for InterruptedScore {
        type Model = Option<i32>;
        type Value = i32;
        fn read<'a>(&self, row: &'a Self::Model) -> Option<&'a i32> {
            row.as_ref()
        }
    }
    impl PropertyReplace for InterruptedScore {
        fn replace(&self, row: &mut Self::Model, value: i32) -> Result<i32, i32> {
            *row = Some(value);
            panic!("interrupt index update after graph mutation");
        }
    }
    impl PrepareField<InterruptedScore, SparseNodeId> for Scores<SparseNodeId> {
        type Replacement = (SparseNodeId, i32, i32);
        fn prepare_field(
            &self,
            id: SparseNodeId,
            row: &Option<i32>,
            _: &InterruptedScore,
            value: &i32,
        ) -> Result<Self::Replacement, SchemaError> {
            <Self as PrepareField<Score, SparseNodeId>>::prepare_field(self, id, row, &Score, value)
        }
        fn commit_field(&mut self, replacement: Self::Replacement) {
            <Self as PrepareField<Score, SparseNodeId>>::commit_field(self, replacement);
        }
    }
    struct NoScan;
    impl<I: Copy + Eq + Hash> ExecuteQuery<Option<i32>, I, Scores<I>> for NoScan {
        fn execute<'a>(
            &self,
            _: impl Iterator<Item = (I, &'a Option<i32>)>,
            _: &Scores<I>,
        ) -> Vec<I> {
            panic!("invalid indexes must not execute the query or scan its rows");
        }
    }

    let mut graph = Graph::new(SparseGraph::new(), (), ()).unwrap();
    let anchor = graph.insert_node(Some(1)).unwrap();
    graph.insert_edge(anchor, anchor, Some(2)).unwrap();
    let stale = graph.insert_node(Some(3)).unwrap();
    assert!(graph.remove_node(stale).unwrap());
    let interrupted = catch_unwind(AssertUnwindSafe(|| {
        graph.set_node_property(anchor, InterruptedScore, 9)
    }));
    assert!(interrupted.is_err());
    assert_eq!(graph.index_state(), IndexState::Invalid);
    let view = IndexedAsyncRead::new(&graph);
    assert!(matches!(
        ready(view.search_nodes(&NoScan)),
        Err(SyncIndexError::InvalidIndexes)
    ));
    assert!(matches!(
        ready(view.search_edges(&NoScan)),
        Err(SyncIndexError::InvalidIndexes)
    ));
    for node in [anchor, stale] {
        assert!(matches!(
            ready(view.search_adjacent_edges(node, EdgeDirection::Both, &NoScan)),
            Err(SyncIndexError::InvalidIndexes)
        ));
    }
}

#[test]
fn indexed_async_adjacency_preserves_direction_order_and_multiplicity() {
    use graph_core::{AsyncInEdges, AsyncOutEdges, AsyncOutNeighbors};

    let mut graph = Graph::new(SparseGraph::new(), (), ()).unwrap();
    let a = graph.insert_node(None).unwrap();
    let b = graph.insert_node(None).unwrap();
    let stale = graph.insert_node(None).unwrap();
    assert!(graph.remove_node(stale).unwrap());
    let first = graph.insert_edge(a, b, None).unwrap();
    let incoming = graph.insert_edge(b, a, None).unwrap();
    let self_loop = graph.insert_edge(a, a, None).unwrap();
    let parallel = graph.insert_edge(a, b, None).unwrap();
    let view = IndexedAsyncRead::new(&graph);

    let mut out = ready(view.out_edges(a)).unwrap();
    let mut incoming_to_a = ready(view.in_edges(a)).unwrap();
    let mut neighbors = ready(view.out_neighbors(a)).unwrap();
    drop(out.next());
    for expected in [Some(first), Some(self_loop), Some(parallel), None, None] {
        assert_eq!(ready(out.next()).unwrap(), expected);
    }
    for expected in [Some(incoming), Some(self_loop), None, None] {
        assert_eq!(ready(incoming_to_a.next()).unwrap(), expected);
    }
    for expected in [Some(b), Some(a), Some(b), None, None] {
        assert_eq!(ready(neighbors.next()).unwrap(), expected);
    }
    assert_eq!(
        ready(ready(view.out_edges(stale)).unwrap().next()).unwrap(),
        None
    );
    assert_eq!(
        ready(ready(view.in_edges(stale)).unwrap().next()).unwrap(),
        None
    );
    assert_eq!(
        ready(ready(view.out_neighbors(stale)).unwrap().next()).unwrap(),
        None
    );
}

#[test]
fn indexed_updates_drive_sync_and_async_queries_on_full_edge_identities() {
    use Bound::{Excluded, Included};
    let mut source = SparseGraph::new();
    let a = source.insert_node(Some(10)).unwrap();
    let b = source.insert_node(Some(20)).unwrap();
    let self_loop = source.insert_edge(a, a, Some(2)).unwrap();
    let mut graph = Graph::new(source, (), ()).unwrap();
    let c = graph.insert_node(None).unwrap();
    let first = graph.insert_edge(a, b, Some(3)).unwrap();
    let parallel = graph.insert_edge(a, b, Some(4)).unwrap();
    let unrelated = graph.insert_edge(b, c, Some(9)).unwrap();

    // ANCHOR: index_update
    graph.set_node_property(a, Score, 30).unwrap();
    graph.set_edge_property(first, Score, 6).unwrap();
    // ANCHOR_END: index_update
    // ANCHOR: guide_hash
    let exact = Score.eq(30);
    let ids: Vec<_> = NodeSearch::search_nodes(&graph, &exact).unwrap().collect();
    assert_eq!(ids, [a]);

    let view = IndexedAsyncRead::new(&graph);
    let mut matches = ready(graph_core::AsyncNodeSearch::search_nodes(&view, &exact)).unwrap();
    assert_eq!(ready(matches.next()).unwrap(), Some(a));
    // ANCHOR_END: guide_hash
    assert!(EdgeSearch::search_edges(&graph, &Score.eq(3))
        .unwrap()
        .next()
        .is_none());
    let nodes = Score
        .eq(30)
        .or(Score.range(Included(10), Included(30)))
        .ordered(Score, SortDirection::Descending);
    assert_eq!(
        NodeSearch::search_nodes(&graph, &nodes)
            .unwrap()
            .collect::<Vec<_>>(),
        [a, b]
    );
    let empty = Score.range(Excluded(2), Excluded(2));
    assert!(EdgeSearch::search_edges(&graph, &empty)
        .unwrap()
        .next()
        .is_none());

    // ANCHOR: guide_range
    let edges = Score
        .range(Included(2), Included(9))
        .and(Score.range(Included(0), Included(10)))
        .ordered(Score, SortDirection::Descending);
    assert_eq!(
        AdjacentEdgeSearch::search_adjacent_edges(&graph, a, EdgeDirection::Both, &edges)
            .unwrap()
            .collect::<Vec<_>>(),
        [first, parallel, self_loop]
    );
    {
        let view = IndexedAsyncRead::new(&graph);
        let mut cursor = ready(AsyncAdjacentEdgeSearch::search_adjacent_edges(
            &view,
            a,
            EdgeDirection::Both,
            &edges,
        ))
        .unwrap();
        for expected in [Some(first), Some(parallel), Some(self_loop), None, None] {
            assert_eq!(ready(cursor.next()).unwrap(), expected);
        }
    }
    // ANCHOR_END: guide_range
    drop(matches);
    use graph_adaptor::{
        DirectionIndependent, GraphAdaptExt, IdMapping, IdentityIndependent, SelectionIndependent,
    };
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    struct External<I>(I);
    struct Wrap;
    impl<I: Copy + Eq + Hash> IdMapping<I> for Wrap {
        type External = External<I>;
        fn to_external(&self, id: I) -> Option<Self::External> {
            Some(External(id))
        }
        fn to_internal(&self, id: Self::External) -> Option<I> {
            Some(id.0)
        }
    }
    let identity = IdentityIndependent::new(&edges);
    let selected = SelectionIndependent::new(&identity);
    let condition = DirectionIndependent::new(&selected);
    let view = (&graph)
        .map_ids(Wrap, Wrap)
        .filter_edges(|id| id != External(parallel))
        .reversed();
    let sync: Vec<_> = AdjacentEdgeSearch::search_adjacent_edges(
        &view,
        External(b),
        EdgeDirection::Outgoing,
        &condition,
    )
    .unwrap()
    .collect();
    assert_eq!(sync, [External(first)]);
    assert!(graph_core::NodePresence::contains_node(&view, External(a)));
    assert!(graph_core::NodePresence::contains_node(&view, External(c)));
    let view = IndexedAsyncRead::new(&graph)
        .map_ids(Wrap, Wrap)
        .filter_edges(|id| id != External(parallel))
        .reversed();
    let mut cursor = ready(AsyncAdjacentEdgeSearch::search_adjacent_edges(
        &view,
        External(b),
        EdgeDirection::Outgoing,
        &condition,
    ))
    .unwrap();
    assert_eq!(ready(cursor.next()).unwrap(), Some(External(first)));
    assert_eq!(
        ready(graph_core::AsyncEdgeEndpoints::endpoints(
            &view,
            External(first)
        ))
        .unwrap(),
        Some((External(b), External(a)))
    );
    assert_eq!(
        ready(graph_core::AsyncEdgeEndpoints::endpoints(
            &view,
            External(parallel)
        ))
        .unwrap(),
        None
    );
    assert_eq!(ready(cursor.next()).unwrap(), None);
    drop(cursor);
    assert!(graph.remove_edge(parallel).unwrap());
    assert!(!graph.remove_edge(parallel).unwrap());
    assert!(graph.remove_node(a).unwrap());
    assert_eq!(
        EdgeSearch::search_edges(&graph, &edges)
            .unwrap()
            .collect::<Vec<_>>(),
        [unrelated]
    );
    assert_eq!(
        NodeSearch::search_nodes(&graph, &nodes)
            .unwrap()
            .collect::<Vec<_>>(),
        [b]
    );
}
