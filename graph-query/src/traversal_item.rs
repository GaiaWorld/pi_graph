//! 同步与异步查询共用的结果表示；不持有图访问 Guard 或隐式路径历史。

/// # 用途
/// 标记节点位置，防止节点与边使用相同 ID 类型时混淆查询步骤。
/// 仅记录身份，不验证节点存在性；所属读取视图由查询入口和执行状态约束。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NodePosition<N> {
    /// 当前节点身份；使用时必须属于该次查询的读取视图。
    pub id: N,
}

/// # 用途
/// 标记边位置，与 NodePosition 在类型上区分；平行边以不同身份表示。
/// 不缓存属性与端点，移动到端点时须使用同一次查询的读取视图。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EdgePosition<E> {
    /// 当前边身份；使用时必须属于该次查询的读取视图。
    pub id: E,
}

/// # 用途
/// 表示同步或异步查询交付的一条结果；P 为当前位置，C 为调用者定义的上下文。
/// 节点流使用 NodePosition，边流使用 EdgePosition；默认上下文为单位值。
/// 不自动保存起点或完整路径，所需来源信息须显式放入 context。
/// 一对一移动转移上下文；一对多步骤要求 C: Clone，各输出按 Clone 语义取得副本。
/// 共享指针的克隆仍共享底层数据，不保证深拷贝；跨异步推进的 Send 约束由执行入口施加。
/// 本类型自身不要求上下文 Clone 或 Send，也不验证位置的图归属与有效性。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Traverser<P, C = ()> {
    /// 当前类型化位置；不隐式持有存储访问对象或业务属性。
    pub position: P,
    /// 此条结果拥有的上下文；是否包含共享状态由调用者选择的类型决定。
    pub context: C,
}
