//! 集合离线构建实现；不依赖协调层或其他芯。
use super::{HashIndex, IndexEnd};
use graph_core::{GraphBase, NodeAccess, NodeIds, NodeRef, PropertyKey};
use graph_storage::{SparseGraph, SparseNodeId};
use std::{
    collections::{HashMap, HashSet},
    convert::Infallible,
    hash::Hash,
};

impl IndexEnd {
    pub(super) fn build_empty_inner<G: GraphBase>(_: &G, _: &()) -> Result<Self, Infallible> {
        Ok(IndexEnd)
    }
}

impl<K> HashIndex<K, SparseNodeId>
where
    K: PropertyKey + Clone,
    K::Model: Sized,
    K::Value: Clone + Eq + Hash,
{
    pub(super) fn build_node_hash_inner<E>(
        graph: &SparseGraph<K::Model, E>,
        key: &K,
    ) -> Result<Self, Infallible> {
        let mut entries: HashMap<K::Value, HashSet<SparseNodeId>> = HashMap::new();
        for id in graph.node_ids() {
            let node = graph.node(id).expect("有效节点枚举必须可读取");
            if let Some(value) = key.read(node.weight()) {
                entries.entry(value.clone()).or_default().insert(id);
            }
        }
        Ok(HashIndex {
            key: key.clone(),
            entries,
        })
    }
}
