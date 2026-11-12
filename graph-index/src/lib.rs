//! 类型化属性索引及拥有型图包装；已实现 SparseGraph 单字段节点 Hash 索引。
//! 默认配置、查询条件分别来自 graph-core 与 graph-query，本包负责具体存储与协调。
//! 依赖 graph-storage 实现具体内存图适配，不为任意后端宣称联合事务能力。
//! 排序索引、多字段、边索引和异步后端仍待实现。

pub mod async_build;
pub use async_build::{AsyncIndexBuildSession, IndexBuildBase, IndexChange};
pub mod async_index;
pub use async_index::{AsyncIndexCollection, AsyncIndexLookup};
pub mod build_metadata;
pub use build_metadata::{IndexBuildCheckpoint, PreparedIndex};
pub mod build_batch;
pub use build_batch::{
    BatchProgress, EdgeIndexBatch, IndexBuildBatch, IndexBuildTarget, NodeIndexBatch,
};
pub mod execution;
pub mod sync_edit;
pub mod sync_query;
pub use sync_query::SyncIndexError;
pub mod model_sets;
pub mod schema;
pub use model_sets::{EdgeIndexes, NodeIndexes};
pub use schema::{
    ConfigureField, Evaluate, ExecuteQuery, FieldLookup, HashSlot, IndexRegistration, ModelIndexes,
    PrepareField, SchemaError, SchemaKey, SortedSlot,
};
pub mod collection;
pub mod indexed;
pub mod publication;
pub mod read_session;
pub use publication::{AsyncIndexPublisher, PublishRequest, PublishStatus, QueryManifest};
pub use read_session::{AsyncIndexRead, IndexReadSession};

pub use collection::{
    HashIndex, IndexBuildError, IndexChain, IndexCollection, IndexEnd, SortedIndex,
};
pub use indexed::{IndexState, IndexedGraph, IndexedGraphError, NodeHashError};
