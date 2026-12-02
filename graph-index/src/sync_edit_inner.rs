//! 多字段索引的协调写入：先准备，提交期间保持 Invalid。
use super::PreparedNodeRemoval;
use crate::{
    EdgeIndexes, IndexState, IndexedGraph, ModelIndexes, NodeIndexes, PrepareField, SyncIndexError,
};
use graph_core::{
    EdgeAccess, EdgeMut, EdgeRef, EdgeRefMut, GraphInsert, GraphRemove, InEdges, NodeAccess,
    NodeMut, NodeRef, NodeRefMut, OutEdges, PropertyReplace,
};
use graph_storage::{SparseEdgeId, SparseGraph, SparseNodeId};
use std::collections::HashSet;

impl<M, E, NS, ES> IndexedGraph<SparseGraph<M, E>, NodeIndexes<M, NS>, EdgeIndexes<E, ES>>
where
    NS: ModelIndexes<M, SparseNodeId>,
    ES: ModelIndexes<E, SparseEdgeId>,
{
    pub(super) fn insert_schema_node_inner(
        &mut self,
        node: M,
    ) -> Result<SparseNodeId, SyncIndexError> {
        self.require_ready()?;
        let addition = self.node_indexes.schema.prepare_add(&node);
        self.state = IndexState::Invalid;
        match self.graph.insert_node(node) {
            Ok(id) => {
                self.node_indexes.schema.add_prepared(id, addition);
                self.state = IndexState::Ready;
                Ok(id)
            }
            Err(error) => {
                drop(addition);
                self.restore_storage_error(error)
            }
        }
    }

    pub(super) fn insert_schema_edge_inner(
        &mut self,
        source: SparseNodeId,
        target: SparseNodeId,
        edge: E,
    ) -> Result<SparseEdgeId, SyncIndexError> {
        self.require_ready()?;
        let addition = self.edge_indexes.schema.prepare_add(&edge);
        self.state = IndexState::Invalid;
        match self.graph.insert_edge(source, target, edge) {
            Ok(id) => {
                self.edge_indexes.schema.add_prepared(id, addition);
                self.state = IndexState::Ready;
                Ok(id)
            }
            Err(error) => {
                drop(addition);
                self.restore_storage_error(error)
            }
        }
    }

    pub(super) fn remove_schema_node_inner(
        &mut self,
        id: SparseNodeId,
    ) -> Result<bool, SyncIndexError> {
        self.require_ready()?;
        let Some(node) = self.graph.node(id) else {
            return Ok(false);
        };
        let mut seen = HashSet::new();
        let prepared = PreparedNodeRemoval {
            node: id,
            node_change: self.node_indexes.schema.prepare_remove(id, node.weight()),
            edge_changes: self
                .graph
                .out_edges(id)
                .chain(self.graph.in_edges(id))
                .filter(|edge| seen.insert(*edge))
                .map(|id| {
                    let edge = self.graph.edge(id).expect("incident edge must exist");
                    self.edge_indexes.schema.prepare_remove(id, edge.weight())
                })
                .collect(),
        };
        self.state = IndexState::Invalid;
        match self.graph.remove_node(prepared.node) {
            Ok(removed) => {
                if removed {
                    self.node_indexes
                        .schema
                        .remove_prepared(prepared.node_change);
                    for change in prepared.edge_changes {
                        self.edge_indexes.schema.remove_prepared(change);
                    }
                } else {
                    drop(prepared);
                }
                self.state = IndexState::Ready;
                Ok(removed)
            }
            Err(error) => {
                drop(prepared);
                self.restore_storage_error(error)
            }
        }
    }

    pub(super) fn remove_schema_edge_inner(
        &mut self,
        id: SparseEdgeId,
    ) -> Result<bool, SyncIndexError> {
        self.require_ready()?;
        let Some(edge) = self.graph.edge(id) else {
            return Ok(false);
        };
        let prepared = self.edge_indexes.schema.prepare_remove(id, edge.weight());
        self.state = IndexState::Invalid;
        match self.graph.remove_edge(id) {
            Ok(removed) => {
                if removed {
                    self.edge_indexes.schema.remove_prepared(prepared);
                } else {
                    drop(prepared);
                }
                self.state = IndexState::Ready;
                Ok(removed)
            }
            Err(error) => {
                drop(prepared);
                self.restore_storage_error(error)
            }
        }
    }

    pub(super) fn set_schema_node_inner<K: PropertyReplace<Model = M>>(
        &mut self,
        id: SparseNodeId,
        key: K,
        value: K::Value,
    ) -> Result<(), SyncIndexError>
    where
        NS: PrepareField<K, SparseNodeId>,
    {
        self.require_ready()?;
        let node = self.graph.node(id).ok_or(SyncIndexError::MissingElement)?;
        let prepared = self
            .node_indexes
            .schema
            .prepare_field(id, node.weight(), &key, &value)
            .map_err(|_| SyncIndexError::WrongProperty)?;
        self.state = IndexState::Invalid;
        let mut node = self.graph.node_mut(id).expect("prepared node must exist");
        match key.replace(node.weight_mut(), value) {
            Ok(old) => {
                self.node_indexes.schema.commit_field(prepared);
                drop(old);
                self.state = IndexState::Ready;
                Ok(())
            }
            Err(rejected) => {
                drop(rejected);
                drop(prepared);
                self.state = IndexState::Ready;
                Err(SyncIndexError::WrongProperty)
            }
        }
    }

    pub(super) fn set_schema_edge_inner<K: PropertyReplace<Model = E>>(
        &mut self,
        id: SparseEdgeId,
        key: K,
        value: K::Value,
    ) -> Result<(), SyncIndexError>
    where
        ES: PrepareField<K, SparseEdgeId>,
    {
        self.require_ready()?;
        let edge = self.graph.edge(id).ok_or(SyncIndexError::MissingElement)?;
        let prepared = self
            .edge_indexes
            .schema
            .prepare_field(id, edge.weight(), &key, &value)
            .map_err(|_| SyncIndexError::WrongProperty)?;
        self.state = IndexState::Invalid;
        let mut edge = self.graph.edge_mut(id).expect("prepared edge must exist");
        match key.replace(edge.weight_mut(), value) {
            Ok(old) => {
                self.edge_indexes.schema.commit_field(prepared);
                drop(old);
                self.state = IndexState::Ready;
                Ok(())
            }
            Err(rejected) => {
                drop(rejected);
                drop(prepared);
                self.state = IndexState::Ready;
                Err(SyncIndexError::WrongProperty)
            }
        }
    }

    fn restore_storage_error<T>(
        &mut self,
        error: graph_storage::GraphError,
    ) -> Result<T, SyncIndexError> {
        self.state = IndexState::Ready;
        Err(SyncIndexError::Storage(error))
    }
}
