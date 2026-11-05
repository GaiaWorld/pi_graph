//! 独立只读投影能力；不依赖完整 Weight 或特定元素引用协议。
/// 独占投影已有数据；不允许改变源类型判别式、图身份或拓扑。
/// 不强制继承只读投影；只对已授权的可写数据暴露能力，不授予索引写入旁路。
pub trait ProjectMut<P> {
    /// 借自本次独占访问的输出，不能比 self/Guard 存活更久。
    type OutputMut<'a>
    where
        Self: 'a;
    /// 成功返回已有字段的可写视图；变体不匹配或无属性返回 None，保持源不变。
    /// 不分配、无业务错误；锁定及内部可变性由源访问对象约束。
    fn project_mut(&mut self) -> Option<Self::OutputMut<'_>>;
}

/// 将当前访问对象投影为由 P 标识的只读表示。
///
/// P 是投影类别，不要求它等同于输出类型。实现可返回普通字段引用，
/// 也可返回由多个字段借用组合的 View；不要求源对象先提供完整 Weight。
/// 不为任意 NodeRef/EdgeRef blanket 实现；普通引用包装在权重支持时转发，Guard 生命周期不变。
///
/// 调用形式为 `Project::<P>::project(&reference)`。若输出借用源对象，
/// 调用方必须保留源对象及其 Guard，不能将输出借用延长到源对象析构之后。
pub trait Project<P> {
    /// 本次投影的输出表示，可借用 self；不强制 Deref、Copy 或 Clone。
    /// 借用输出不得比本次 self 借用存活更久，不能绕过源对象的 Guard。
    type Output<'a>
    where
        Self: 'a;

    /// 从当前对象投影，不消费 self，不修改业务数据、身份或拓扑。
    ///
    /// 成功返回 Some(output)；源对象不属于 P 对应的类型或不具备所需字段时
    /// 返回 None，不改变源对象状态。None 不表示 I/O、锁获取或存储损坏错误；
    /// 这些访问失败须在取得源对象的能力边界处理，不由本协议编码。
    ///
    /// 同一源状态及投影类别应产生语义一致的结果。本协议不承诺额外快照一致性，
    /// 并发与锁约束沿用源访问对象；Guard 仍由源对象拥有。
    fn project(&self) -> Option<Self::Output<'_>>;
}
