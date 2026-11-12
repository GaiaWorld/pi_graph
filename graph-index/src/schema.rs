//! 多字段索引的静态 schema、构造配置及查询候选能力；无需 Any/TypeId。
use graph_core::{IndexKind, PropertyIndexConfig, PropertyIndexDefaults, PropertyKey};
use graph_query::{PropertyQuery, SortDirection};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    hash::Hash,
};

/// 稳定字段身份：同一模型内每个物理字段拥有不同 ordinal。
/// 同一键类型的不同值必须指向同一字段；动态字段键不属于本轮 schema。
/// ordinal 仅用于同 schema 内重复注册校验，不跨版本持久化、不替代类型检查。
pub trait SchemaKey: PropertyIndexDefaults + Clone + Eq {
    /// 按变体声明次序及字段次序分配，包含未索引字段，不能重复。
    const ORDINAL: usize;
}

/// 无类型擦除的单种索引配置；Hash 和 Sorted 分别注册，不要求值同时满足两类约束。
pub struct IndexRegistration<K: SchemaKey> {
    /// 唯一字段键。
    pub key: K,
    /// 相对模型默认值的覆盖，只控制本注册种类。
    pub selection: graph_core::IndexOverride,
}

/// 运行时可禁用的 Hash 槽位；注册即要求值 Clone + Eq + Hash，关闭不取消静态约束。
///
/// f32 缺少本槽要求的比较/哈希能力，禁用时仍拒绝注册。
/// ```compile_fail,E0277
/// use graph_core::{PropertyKey, PropertyIndexDefaults};
/// use graph_index::SchemaKey;
/// #[derive(Clone, PartialEq, Eq)]
/// struct Key;
/// impl PropertyKey for Key {
///     type Model = f32;
///     type Value = f32;
///     fn read<'a>(&self, model: &'a f32) -> Option<&'a f32> { Some(model) }
/// }
/// impl PropertyIndexDefaults for Key {
///     const INDEXES: &'static [graph_core::IndexKind] = &[];
/// }
/// impl SchemaKey for Key { const ORDINAL: usize = 0; }
/// let _slot = graph_index::HashSlot::<Key,u32> { key: Key, entries: None };
/// ```
pub struct HashSlot<K: SchemaKey, I: Copy + Eq + Hash>
where
    K::Value: Clone + Eq + Hash,
{
    /// schema 字段键，关闭时仍保留以识别字段。
    pub key: K,
    /// None 为关闭，Some 为完整可查询索引；Some(empty) 不等同于关闭。
    pub entries: Option<HashMap<K::Value, HashSet<I>>>,
}

/// 可禁用的排序槽位；按字段值 Ord 排列，普通查询不承诺输出顺序。
///
/// f32 缺少本槽要求的比较/哈希能力，禁用时仍拒绝注册。
/// ```compile_fail,E0277
/// use graph_core::{PropertyKey, PropertyIndexDefaults};
/// use graph_index::SchemaKey;
/// #[derive(Clone, PartialEq, Eq)]
/// struct Key;
/// impl PropertyKey for Key {
///     type Model = f32;
///     type Value = f32;
///     fn read<'a>(&self, model: &'a f32) -> Option<&'a f32> { Some(model) }
/// }
/// impl PropertyIndexDefaults for Key {
///     const INDEXES: &'static [graph_core::IndexKind] = &[];
/// }
/// impl SchemaKey for Key { const ORDINAL: usize = 0; }
/// let _slot = graph_index::SortedSlot::<Key,u32> { key: Key, entries: None };
/// ```
pub struct SortedSlot<K: SchemaKey, I: Copy + Eq + Hash>
where
    K::Value: Clone + Ord,
{
    /// schema 字段键，节点/边角色由外层集合绑定。
    pub key: K,
    /// None 为关闭；同值桶不承诺身份次序。
    pub entries: Option<BTreeMap<K::Value, HashSet<I>>>,
}

/// 构造配置错误，必须在图写入之前报告；不是 panic 捕获容器。
#[derive(Debug)]
pub enum SchemaError {
    /// 同一字段同一种索引重复注册，即使其中一个被禁用也拒绝。
    DuplicateRegistration {
        /// schema 内字段序号。
        ordinal: usize,
        /// 冲突索引种类。
        kind: IndexKind,
    },
    /// 配置启用的种类没有类型化注册能力，不能静默扫描冒充启用。
    UnregisteredKind {
        /// 配置字段序号。
        ordinal: usize,
        /// 缺少的索引种类。
        kind: IndexKind,
    },
    /// 同一字段重复输入覆盖，包括相同内容及 Default/Default。
    DuplicateOverride {
        /// 重复输入的字段序号。
        ordinal: usize,
    },
    /// 配置引用的字段不属于当前 schema。
    WrongField,
}

/// 一个业务模型的完整静态索引 schema，可由新属性 derive 生成或手写实现。
/// 业务模型不强制 Clone/static；具体注册字段才承担 Clone/Hash/Ord 约束。
/// Schema 与运行内容分开：未索引字段也有键和扫描语义，不强制所有字段可比较。
pub trait ModelIndexes<M: ?Sized, I: Copy + Eq + Hash>: Sized {
    /// 不含运行索引内容的类型化配置，支持构造时覆盖和之后重建。
    type Config;
    /// 一次字段变更涉及全部注册槽位的准备材料，不借用将被改写的模型。
    type Change;
    /// 新记录所有字段的拥有型键材料，不含尚未分配的身份。
    type Addition;
    /// # 用途
    /// self 为启用配置对应集合；model 是新记录，准备完整键材料而不写索引。
    fn prepare_add(&self, model: &M) -> Self::Addition;
    /// # 用途
    /// self 为协调层 Invalid 中的集合；id 为底层刚分配的完整身份。
    /// change 为已准备新记录键，不再克隆模型字段；提交时 panic 保持 Invalid。
    fn add_prepared(&mut self, id: I, change: Self::Addition);
    /// # 用途
    /// config 为当前模型配置；只校验重复/支持能力，不读图或创建实际索引。
    /// 正常 Err 不修改配置；自定义 Eq/Clone panic 原样传播。
    fn validate(config: &Self::Config) -> Result<(), SchemaError>;
    /// # 用途
    /// config 已通过 validate；返回按配置分配的空索引，不代表已完成图扫描。
    /// 构造期间不发布任何图包装，不修改业务数据。
    fn empty(config: &Self::Config) -> Result<Self, SchemaError>;
    /// # 用途
    /// self 为私有构建集合；id 是当前角色完整身份；model 为对应业务权重。
    /// 为所有启用字段登记克隆键值；不匹配字段跳过。无业务 Err，panic 由调用方失效隔离。
    fn add(&mut self, id: I, model: &M);
    /// # 用途
    /// self 为已有完整集合；id 及 model 表示变更前真实记录。
    /// 预先克隆所有需移除的键，不要求整个模型 Clone；不修改现有索引。
    fn prepare_remove(&self, id: I, model: &M) -> Self::Change;
    /// # 用途
    /// self 为可提交集合；change 是本集合准备的旧记录移除材料，不得重复使用。
    /// 删除全部对应旧项，不改变图；panic 时由协调层保持 Invalid。
    fn remove_prepared(&mut self, change: Self::Change);
}

/// 同一字段在某 schema 中的静态检索入口，避免异构链的重叠 blanket impl。
/// derive 为每个字段生成一个实现；手写 schema 可显式实现，缺少索引返回 None。
/// Some 候选必须完整且去重，允许最终读取模型复核；None 表示选择扫描而非空命中。
pub trait FieldLookup<K: PropertyKey, I: Copy + Eq + Hash> {
    /// # 用途
    /// value 是完整字段值；优先 Hash，也可用排序桶；关闭或无索引返回 None。
    fn equal(&self, key: &K, value: &K::Value) -> Option<Vec<I>>
    where
        K::Value: Eq;
    /// # 用途
    /// lower/upper 为范围边界；倒置或排除相等区间为空，不 panic。
    /// 没有启用排序索引返回 None；不承诺 ID 次序。
    fn range(
        &self,
        key: &K,
        lower: &std::ops::Bound<K::Value>,
        upper: &std::ops::Bound<K::Value>,
    ) -> Option<Vec<I>>
    where
        K::Value: Ord;
    /// # 用途
    /// key/direction 指定字段及顺序；返回按值排序的完整身份，同值顺序任意。
    /// 无启用排序索引返回 None，由执行层扫描后排序。
    fn ordered(&self, key: &K, direction: SortDirection) -> Option<Vec<I>>
    where
        K::Value: Ord;
}

/// schema 的类型化配置覆盖能力；每个字段一份最终设置，重复输入须拒绝。
/// 不注册的新索引通过另一个具体静态 schema 扩充，不能仅改 bool 或假定 IndexChain 自带执行能力。
pub trait ConfigureField<K: SchemaKey> {
    /// # 用途
    /// self 为尚未用于构造的配置；config 覆盖该字段 Hash/Sorted 的默认选择。
    /// 不支持 Enabled/重复字段时 Err 且保留原配置；不建立索引或改变运行图。
    fn configure(&mut self, config: PropertyIndexConfig<K>) -> Result<(), SchemaError>;
}

/// 对任意模型字段准备新键与提交替换的 schema 扩展；由 derive 按字段生成实现。
/// Value 只按该字段注册能力约束，不要求完整模型 Clone，也不为未索引字段强加 Clone。
pub trait PrepareField<K: PropertyKey, I: Copy + Eq + Hash> {
    /// 拥有旧/新键的材料，覆盖该字段的全部 Hash/Sorted 槽；未索引字段可为空材料。
    /// 同字段双注册时各槽独立启停，各自预备拥有型新键；提交时不得再克隆字段。
    /// 准备完成不等于提交完成；Hash/Eq/Ord/分配在提交时仍可能 panic，由协调层失效。
    type Replacement;
    /// # 用途
    /// self 为 Ready 集合；id/model 是目标当前身份/数据；key/value 是新字段值。
    /// 普通字段不适用返回 WrongField，不修改模型或索引；所有可失败准备在提交前完成。
    fn prepare_field(
        &self,
        id: I,
        model: &K::Model,
        key: &K,
        value: &K::Value,
    ) -> Result<Self::Replacement, SchemaError>;
    /// # 用途
    /// self 已处于协调层 Invalid 阶段；change 属于该集合且字段替换已经成功。
    /// 同时移除旧键/加入新键，不能分种类发布；不返回业务 Err，panic 由协调层隔离。
    fn commit_field(&mut self, change: Self::Replacement);
}

/// 后端执行结构化过滤条件的桥接，不对所有闭包或任意类型提供默认执行。
/// 实现范围：All、Equal、Range、And/Or，模型相同；不把 Ordered 当作可嵌套谓词。
pub trait Evaluate<M: ?Sized, I: Copy + Eq + Hash, S>: PropertyQuery<Model = M> {
    /// # 用途
    /// self 为条件；model 为当前数据，返回精确匹配，不读写图或索引。
    fn matches(&self, model: &M) -> bool;
    /// # 用途
    /// self 为条件；indexes 为同一图状态的完整集合；None 退回枚举扫描。
    /// And 可选较小候选，Or 必须完整合并两侧或全量扫描；结果仍须 matches 复核。
    fn candidates(&self, indexes: &S) -> Option<Vec<I>>;
}

/// 查询结果的全局排序扩展；过滤与排序模型相同，不改变普通 Evaluate 的无序契约。
pub trait ExecuteQuery<M: ?Sized, I: Copy + Eq + Hash, S> {
    /// # 用途
    /// self 为完整查询；rows 为图枚举得到的有效身份/模型借用，indexes 同一状态。
    /// 返回完整、去重结果；Ordered 按指定字段值排序，无排序字段的变体不返回。
    /// rows 为完整行流；候选按完整身份限制 rows，不要求执行器反查外部模型。
    /// 无效候选不在 rows 中，不输出；调用方须先拒绝 Invalid，不用扫描掩盖失效。
    /// 首版允许 O(V/E) 行枚举及候选/结果物化，不承诺稳定分页或多字段排序。
    fn execute<'a>(&self, rows: impl Iterator<Item = (I, &'a M)>, indexes: &S) -> Vec<I>
    where
        M: 'a;
}
