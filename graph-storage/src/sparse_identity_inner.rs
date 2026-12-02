//! 独立身份的宏展开实现；不包含图或查询状态。
pi_slotmap::new_key_type! {
    /// 稀疏节点代际身份。
    pub struct SparseNodeId;
    /// 稀疏边代际身份。
    pub struct SparseEdgeId;
    /// 私有邻接关联身份。
    pub struct LinkId;
}
