//! 类型化属性读取与索引建议；不依赖查询语法或具体索引容器。

/// 一个字段在具体业务模型中的身份；不同变体的同名字段使用不同键类型。
/// 泛型模型的键必须携带原模型泛型，不以字符串或 TypeId 作为唯一身份。
/// 节点键可另实现 NodeProperty，边键可另实现 EdgeProperty；其 Value 必须相同。
pub trait PropertyKey {
    /// 属性所属的完整业务模型，不是图或借用视图。
    type Model: ?Sized;
    /// 字段的完整值类型；`Option<T>` 仍是 `Option<T>`，不自动拆成可空属性。
    type Value;
    /// # 用途
    /// self 为字段标识；model 为所属模型的当前只读数据。
    /// 变体匹配返回字段引用，不匹配返回 None；不克隆、不分配、不修改数据。
    /// None 表示属性不适用，不表示 I/O 错误；读取失败在取得 model 前报告。
    fn read<'a>(&self, model: &'a Self::Model) -> Option<&'a Self::Value>;
}

/// 业务模型字段的受控替换原语；只用于拥有独占模型访问权的协调层。
/// 不直接维护图索引，也不向 IndexedGraph 调用方暴露底层模型可变借用。
pub trait PropertyReplace: PropertyKey {
    /// # 用途
    /// self 标识字段；model 为待修改模型；value 为交给字段的新完整值。
    /// 变体匹配时替换字段并返回旧值，不改变模型变体；不克隆字段值。
    /// 变体不匹配返回 Err(value)，model 原样保留；不表达业务验证或 I/O 失败。
    /// 调用方须先完成业务校验与索引准备，再在联合提交中调用；不能把本原语
    /// 独立调用成功误认为数据与索引已经一致。属性键不得通过其他字段计算 read 值。
    fn replace(
        &self,
        model: &mut Self::Model,
        value: Self::Value,
    ) -> Result<Self::Value, Self::Value>;
}

/// 派生声明中的索引种类，不选择具体容器、不表达唯一性。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IndexKind {
    /// 等值索引；实际建立时要求属性值满足 Eq + Hash。
    Hash,
    /// 排序索引，按属性值有序组织，可用于有序访问及范围检索；建立时要求 Ord。
    Sorted,
}

/// 属性键提供的默认优化建议，可被构造阶段覆盖或禁用。
/// 无声明不表示属性不可查询；无索引时允许语义一致的扫描。
pub trait PropertyIndexDefaults: PropertyKey {
    /// 同一属性的默认索引集合，不重复；允许同时包含 Hash 与 Sorted。
    const INDEXES: &'static [IndexKind];
}

/// 单种索引相对模型默认值的覆盖方式；只用于构造配置，不在线改变索引。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexOverride {
    /// 沿用该属性 PropertyIndexDefaults 的对应种类声明。
    Default,
    /// 即使模型声明了该索引，也不建立；查询允许扫描。
    Disabled,
    /// 即使模型未声明，也要求构造阶段建立；不满足类型/后端约束时构造失败。
    Enabled,
}

/// 一个具体属性的索引构造配置；Hash 与 Sorted 独立覆盖，可同时启用。
/// 本类型只描述意图，不宣称索引已存在；构造器须校验字段类型及后端能力。
/// 同一属性键的重复配置不得用静默覆盖掩盖，构造阶段必须报告冲突。
pub struct PropertyIndexConfig<K: PropertyIndexDefaults> {
    /// 属性身份；节点/边及模型归属由 K 的类型表达，不依赖字符串。
    pub key: K,
    /// Hash 索引相对模型默认声明的覆盖。
    pub hash: IndexOverride,
    /// 排序索引相对模型默认声明的覆盖。
    pub sorted: IndexOverride,
}

/// 边属性受控更新的类型化键；与 NodeProperty 对称，不要求统一 Value 枚举。
pub trait EdgeProperty {
    /// 完整属性值类型；不强制 Clone、Eq 或 Hash。
    type Value;
}
