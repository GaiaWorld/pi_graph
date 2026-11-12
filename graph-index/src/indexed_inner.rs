//! 同步协调实现；不依赖其他模块的芯。
use super::{IndexState, IndexedGraph, IndexedGraphError, NodeHashError};
use crate::collection::{HashIndex, IndexCollection, IndexEnd};
use graph_core::{
    GraphBase, GraphInsert, GraphRemove, NodeAccess, NodeMut, NodeRef, NodeRefMut, PropertyKey,
    PropertyReplace,
};
use graph_storage::{SparseGraph, SparseNodeId};
use std::{convert::Infallible, hash::Hash};

impl<M, E, K> IndexedGraph<SparseGraph<M, E>, HashIndex<K, SparseNodeId>, IndexEnd>
where
    K: PropertyKey<Model = M> + Clone + Eq,
    K::Value: Clone + Eq + Hash,
{
    pub(super) fn search_nodes_inner(
        &self,
        query: &graph_query::Equal<K>,
    ) -> Result<impl Iterator<Item = SparseNodeId> + '_, IndexedGraphError<Infallible, Infallible>>
    {
        if self.state != IndexState::Ready {
            return Err(IndexedGraphError::InvalidIndexes);
        }
        if self.node_indexes.key != query.key {
            return Err(IndexedGraphError::WrongProperty);
        }
        Ok(self
            .node_indexes
            .entries
            .get(&query.value)
            .into_iter()
            .flat_map(|ids| ids.iter().copied()))
    }

    pub(super) fn insert_node_inner(&mut self, node: M) -> Result<SparseNodeId, NodeHashError> {
        if self.state != IndexState::Ready {
            return Err(NodeHashError::InvalidIndexes);
        }
        let value = self.node_indexes.key.read(&node).cloned();
        self.state = IndexState::Invalid;
        let id = match self.graph.insert_node(node) {
            Ok(id) => id,
            Err(error) => {
                self.state = IndexState::Ready;
                return Err(NodeHashError::Storage(error));
            }
        };
        if let Some(value) = value {
            self.node_indexes
                .entries
                .entry(value)
                .or_default()
                .insert(id);
        }
        self.state = IndexState::Ready;
        Ok(id)
    }

    pub(super) fn remove_node_inner(&mut self, id: SparseNodeId) -> Result<bool, NodeHashError> {
        if self.state != IndexState::Ready {
            return Err(NodeHashError::InvalidIndexes);
        }
        let Some(node) = self.graph.node(id) else {
            return Ok(false);
        };
        let value = self.node_indexes.key.read(node.weight()).cloned();
        drop(node);
        self.state = IndexState::Invalid;
        let removed = match self.graph.remove_node(id) {
            Ok(removed) => removed,
            Err(error) => {
                self.state = IndexState::Ready;
                return Err(NodeHashError::Storage(error));
            }
        };
        if let Some(value) = value {
            remove_entry(&mut self.node_indexes, &value, id);
        }
        self.state = IndexState::Ready;
        Ok(removed)
    }

    pub(super) fn set_node_property_inner(
        &mut self,
        id: SparseNodeId,
        key: K,
        value: K::Value,
    ) -> Result<(), NodeHashError>
    where
        K: PropertyReplace,
    {
        if self.state != IndexState::Ready {
            return Err(NodeHashError::InvalidIndexes);
        }
        if key != self.node_indexes.key {
            return Err(NodeHashError::WrongProperty);
        }
        let node = self.graph.node(id).ok_or(NodeHashError::MissingNode)?;
        let before = key
            .read(node.weight())
            .ok_or(NodeHashError::WrongProperty)?
            .clone();
        drop(node);
        let after = value.clone();
        self.state = IndexState::Invalid;
        let mut node = self
            .graph
            .node_mut(id)
            .expect("已校验身份在独占访问中保持有效");
        let old = match key.replace(node.weight_mut(), value) {
            Ok(old) => old,
            Err(rejected) => {
                drop(rejected);
                self.state = IndexState::Ready;
                return Err(NodeHashError::WrongProperty);
            }
        };
        drop(node);
        remove_entry(&mut self.node_indexes, &before, id);
        self.node_indexes
            .entries
            .entry(after)
            .or_default()
            .insert(id);
        drop(old);
        drop(before);
        self.state = IndexState::Ready;
        Ok(())
    }
}

fn remove_entry<K>(index: &mut HashIndex<K, SparseNodeId>, value: &K::Value, id: SparseNodeId)
where
    K: PropertyKey,
    K::Value: Clone + Eq + Hash,
{
    if let Some(ids) = index.entries.get_mut(value) {
        ids.remove(&id);
        if ids.is_empty() {
            index.entries.remove(value);
        }
    }
}

impl<G, N, E> IndexedGraph<G, N, E>
where
    G: GraphBase,
    N: IndexCollection<G>,
    E: IndexCollection<G>,
{
    pub(super) fn new_inner(
        graph: G,
        node_config: N::Config,
        edge_config: E::Config,
    ) -> Result<Self, IndexedGraphError<N::Error, E::Error>> {
        let node_indexes =
            N::build(&graph, &node_config).map_err(IndexedGraphError::NodeIndexes)?;
        let edge_indexes =
            E::build(&graph, &edge_config).map_err(IndexedGraphError::EdgeIndexes)?;
        Ok(Self {
            graph,
            node_indexes,
            edge_indexes,
            node_config,
            edge_config,
            state: IndexState::Ready,
        })
    }

    pub(super) fn rebuild_indexes_inner(
        &mut self,
    ) -> Result<(), IndexedGraphError<N::Error, E::Error>> {
        self.state = IndexState::Invalid;
        let nodes =
            N::build(&self.graph, &self.node_config).map_err(IndexedGraphError::NodeIndexes)?;
        let edges =
            E::build(&self.graph, &self.edge_config).map_err(IndexedGraphError::EdgeIndexes)?;
        let old_nodes = std::mem::replace(&mut self.node_indexes, nodes);
        let old_edges = std::mem::replace(&mut self.edge_indexes, edges);
        drop(old_nodes);
        drop(old_edges);
        self.state = IndexState::Ready;
        Ok(())
    }

    pub(super) fn index_state_inner(&self) -> IndexState {
        self.state
    }
}
