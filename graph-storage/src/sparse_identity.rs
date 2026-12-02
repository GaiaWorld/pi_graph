//! Sparse 独立代际身份定义；不承载图主流程状态。
#[path = "sparse_identity_inner.rs"]
mod sparse_identity_inner;
/// 私有邻接链接身份，仅属于本图共享链接池。
pub(crate) use sparse_identity_inner::LinkId;
/// 稀疏边代际键；自环和平行边分别拥有身份，回绕边界同节点键。
pub use sparse_identity_inner::SparseEdgeId;
/// 稀疏节点代际键，仅用于创建它的图；同槽位代际回绕后不保证失效。
pub use sparse_identity_inner::SparseNodeId;
