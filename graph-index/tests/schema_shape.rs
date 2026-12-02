//! 预期派生形态的具体编译样本；不执行任何未实现方法。
#![allow(dead_code)]
use graph_core::{
    IndexKind, IndexOverride, NodeProperty, PropertyIndexConfig, PropertyIndexDefaults,
    PropertyKey, PropertyReplace,
};
use graph_index::{
    ConfigureField, EdgeIndexes, FieldLookup, HashSlot, IndexedGraph, ModelIndexes, NodeIndexes,
    PrepareField, SchemaError, SchemaKey, SortedSlot,
};
use graph_core::NodeSearch;
use graph_index::{PredicateExt, PropertyQueryExt, SortDirection};
use graph_storage::{SparseGraph, SparseNodeId};
use std::{hash::Hash, marker::PhantomData, ops::Bound};

// 刻意不实现 Clone/Eq/Hash/Ord；借用生命周期阻止样本隐含 static 要求。
struct Payload<'a>(&'a str);
// 排序字段刻意不实现 Hash，验证排序注册不引入 Hash 约束。
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Rank(u32);
// 模型本身不实现 Clone。
enum User<'a> {
    Person {
        name: String,
        rank: Rank,
        payload: Payload<'a>,
    },
    Guest,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct UserPersonNameKey<'a>(PhantomData<fn(&User<'a>)>);
impl<'a> PropertyKey for UserPersonNameKey<'a> {
    type Model = User<'a>;
    type Value = String;
    fn read<'m>(&self, _: &'m User<'a>) -> Option<&'m Self::Value> {
        todo!("样本读取尚未实现")
    }
}
impl<'a> PropertyReplace for UserPersonNameKey<'a> {
    fn replace(&self, _: &mut User<'a>, _: Self::Value) -> Result<Self::Value, Self::Value> {
        todo!("样本替换尚未实现")
    }
}
impl<'a> NodeProperty for UserPersonNameKey<'a> {
    type Value = String;
}
impl<'a> PropertyIndexDefaults for UserPersonNameKey<'a> {
    const INDEXES: &'static [IndexKind] = &[IndexKind::Hash, IndexKind::Sorted];
}
impl<'a> SchemaKey for UserPersonNameKey<'a> {
    const ORDINAL: usize = 0;
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct UserPersonRankKey<'a>(PhantomData<fn(&User<'a>)>);
impl<'a> PropertyKey for UserPersonRankKey<'a> {
    type Model = User<'a>;
    type Value = Rank;
    fn read<'m>(&self, _: &'m User<'a>) -> Option<&'m Self::Value> {
        todo!("样本读取尚未实现")
    }
}
impl<'a> PropertyReplace for UserPersonRankKey<'a> {
    fn replace(&self, _: &mut User<'a>, _: Self::Value) -> Result<Self::Value, Self::Value> {
        todo!("样本替换尚未实现")
    }
}
impl<'a> NodeProperty for UserPersonRankKey<'a> {
    type Value = Rank;
}
impl<'a> PropertyIndexDefaults for UserPersonRankKey<'a> {
    const INDEXES: &'static [IndexKind] = &[IndexKind::Sorted];
}
impl<'a> SchemaKey for UserPersonRankKey<'a> {
    const ORDINAL: usize = 1;
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct UserPersonPayloadKey<'a>(PhantomData<fn(&User<'a>)>);
impl<'a> PropertyKey for UserPersonPayloadKey<'a> {
    type Model = User<'a>;
    type Value = Payload<'a>;
    fn read<'m>(&self, _: &'m User<'a>) -> Option<&'m Self::Value> {
        todo!("样本读取尚未实现")
    }
}
impl<'a> PropertyReplace for UserPersonPayloadKey<'a> {
    fn replace(&self, _: &mut User<'a>, _: Self::Value) -> Result<Self::Value, Self::Value> {
        todo!("样本替换尚未实现")
    }
}
impl<'a> NodeProperty for UserPersonPayloadKey<'a> {
    type Value = Payload<'a>;
}
impl<'a> PropertyIndexDefaults for UserPersonPayloadKey<'a> {
    const INDEXES: &'static [IndexKind] = &[];
}
impl<'a> SchemaKey for UserPersonPayloadKey<'a> {
    const ORDINAL: usize = 2;
}

// 每个物理字段只有一份覆盖记录，None 为尚未输入覆盖；Some(Default/Default) 仍算已输入。
struct UserIndexConfig<'a> {
    name: Option<PropertyIndexConfig<UserPersonNameKey<'a>>>,
    rank: Option<PropertyIndexConfig<UserPersonRankKey<'a>>>,
    payload: Option<PropertyIndexConfig<UserPersonPayloadKey<'a>>>,
}
struct UserIndexes<'a, I: Copy + Eq + Hash> {
    // 同一物理字段共享字段身份，但两种容器各自拥有键值。
    name_hash: HashSlot<UserPersonNameKey<'a>, I>,
    name_sorted: SortedSlot<UserPersonNameKey<'a>, I>,
    rank: SortedSlot<UserPersonRankKey<'a>, I>,
}
// Option 表示该字段槽关闭或变体不适用，无需克隆 Payload 或整个 User。
struct UserAddition {
    name: DualSlotKeys<String>,
    rank: Option<Rank>,
}
struct UserRemoval<I> {
    id: I,
    keys: UserAddition,
}
// 两槽独立启停，且各自需要拥有新键；所有 Clone 在 prepare 阶段完成。
// None 是该槽不参与本次维护，不能仅用一个共享 Option 表达两槽状态。
struct DualSlotKeys<V> {
    hash: Option<V>,
    sorted: Option<V>,
}
// 一份材料覆盖同字段全部槽，不分别向外提交 Hash/Sorted。
struct NameReplacement<I> {
    id: I,
    before: DualSlotKeys<String>,
    after: DualSlotKeys<String>,
}
struct FieldReplacement<I, V> {
    id: I,
    before: Option<V>,
    after: Option<V>,
}
impl<'a, I: Copy + Eq + Hash> ModelIndexes<User<'a>, I> for UserIndexes<'a, I> {
    type Config = UserIndexConfig<'a>;
    type Addition = UserAddition;
    type Change = UserRemoval<I>;
    fn validate(_: &Self::Config) -> Result<(), SchemaError> {
        todo!("样本配置校验尚未实现")
    }
    fn empty(_: &Self::Config) -> Result<Self, SchemaError> {
        todo!("样本空集合尚未实现")
    }
    fn prepare_add(&self, _: &User<'a>) -> Self::Addition {
        todo!("样本插入准备尚未实现")
    }
    fn add_prepared(&mut self, _: I, _: Self::Addition) {
        todo!("样本插入提交尚未实现")
    }
    fn add(&mut self, _: I, _: &User<'a>) {
        todo!("样本离线构建尚未实现")
    }
    fn prepare_remove(&self, _: I, _: &User<'a>) -> Self::Change {
        todo!("样本删除准备尚未实现")
    }
    fn remove_prepared(&mut self, _: Self::Change) {
        todo!("样本删除提交尚未实现")
    }
}

impl<'a> ConfigureField<UserPersonNameKey<'a>> for UserIndexConfig<'a> {
    fn configure(
        &mut self,
        _: PropertyIndexConfig<UserPersonNameKey<'a>>,
    ) -> Result<(), SchemaError> {
        todo!("样本覆盖尚未实现")
    }
}
impl<'a, I: Copy + Eq + Hash> PrepareField<UserPersonNameKey<'a>, I> for UserIndexes<'a, I> {
    type Replacement = NameReplacement<I>;
    fn prepare_field(
        &self,
        _: I,
        _: &User<'a>,
        _: &UserPersonNameKey<'a>,
        _: &String,
    ) -> Result<Self::Replacement, SchemaError> {
        todo!("样本字段准备尚未实现")
    }
    fn commit_field(&mut self, _: Self::Replacement) {
        todo!("样本字段提交尚未实现")
    }
}

impl<'a, I: Copy + Eq + Hash> FieldLookup<UserPersonNameKey<'a>, I> for UserIndexes<'a, I> {
    fn equal(&self, _: &UserPersonNameKey<'a>, _: &String) -> Option<Vec<I>> {
        todo!("样本等值候选尚未实现")
    }
    fn range(
        &self,
        _: &UserPersonNameKey<'a>,
        _: &Bound<String>,
        _: &Bound<String>,
    ) -> Option<Vec<I>> {
        todo!("样本范围候选尚未实现")
    }
    fn ordered(&self, _: &UserPersonNameKey<'a>, _: SortDirection) -> Option<Vec<I>> {
        todo!("样本排序候选尚未实现")
    }
}

impl<'a> ConfigureField<UserPersonRankKey<'a>> for UserIndexConfig<'a> {
    fn configure(
        &mut self,
        _: PropertyIndexConfig<UserPersonRankKey<'a>>,
    ) -> Result<(), SchemaError> {
        todo!("样本覆盖尚未实现")
    }
}
impl<'a, I: Copy + Eq + Hash> PrepareField<UserPersonRankKey<'a>, I> for UserIndexes<'a, I> {
    type Replacement = FieldReplacement<I, Rank>;
    fn prepare_field(
        &self,
        _: I,
        _: &User<'a>,
        _: &UserPersonRankKey<'a>,
        _: &Rank,
    ) -> Result<Self::Replacement, SchemaError> {
        todo!("样本字段准备尚未实现")
    }
    fn commit_field(&mut self, _: Self::Replacement) {
        todo!("样本字段提交尚未实现")
    }
}

impl<'a, I: Copy + Eq + Hash> FieldLookup<UserPersonRankKey<'a>, I> for UserIndexes<'a, I> {
    fn equal(&self, _: &UserPersonRankKey<'a>, _: &Rank) -> Option<Vec<I>> {
        todo!("样本等值候选尚未实现")
    }
    fn range(&self, _: &UserPersonRankKey<'a>, _: &Bound<Rank>, _: &Bound<Rank>) -> Option<Vec<I>> {
        todo!("样本范围候选尚未实现")
    }
    fn ordered(&self, _: &UserPersonRankKey<'a>, _: SortDirection) -> Option<Vec<I>> {
        todo!("样本排序候选尚未实现")
    }
}

impl<'a> ConfigureField<UserPersonPayloadKey<'a>> for UserIndexConfig<'a> {
    fn configure(
        &mut self,
        _: PropertyIndexConfig<UserPersonPayloadKey<'a>>,
    ) -> Result<(), SchemaError> {
        todo!("样本覆盖尚未实现")
    }
}
impl<'a, I: Copy + Eq + Hash> PrepareField<UserPersonPayloadKey<'a>, I> for UserIndexes<'a, I> {
    type Replacement = ();
    fn prepare_field(
        &self,
        _: I,
        _: &User<'a>,
        _: &UserPersonPayloadKey<'a>,
        _: &Payload<'a>,
    ) -> Result<Self::Replacement, SchemaError> {
        todo!("样本字段准备尚未实现")
    }
    fn commit_field(&mut self, _: Self::Replacement) {
        todo!("样本字段提交尚未实现")
    }
}

// 同一业务模型可用于两角色；实际 ID 类型由包装决定，不按端点对标识边。
type Users<'a> = IndexedGraph<
    SparseGraph<User<'a>, User<'a>>,
    NodeIndexes<User<'a>, UserIndexes<'a, SparseNodeId>>,
    EdgeIndexes<User<'a>, UserIndexes<'a, graph_storage::SparseEdgeId>>,
>;
fn consume<'a>(
    graph: &mut Users<'a>,
    config: &mut UserIndexConfig<'a>,
    id: SparseNodeId,
    borrowed: &'a str,
) -> Result<(), SchemaError> {
    config.configure(PropertyIndexConfig {
        key: UserPersonNameKey(PhantomData),
        hash: IndexOverride::Disabled,
        sorted: IndexOverride::Default,
    })?;
    let query = UserPersonNameKey(PhantomData)
        .eq(String::from("alice"))
        .and(UserPersonRankKey(PhantomData).range(Bound::Included(Rank(1)), Bound::Unbounded))
        .ordered(UserPersonRankKey(PhantomData), SortDirection::Descending);
    let _result = NodeSearch::search_nodes(graph, &query);
    let _dual_update =
        graph.set_node_property(id, UserPersonNameKey(PhantomData), String::from("bob"));
    let _update = graph.set_node_property(id, UserPersonPayloadKey(PhantomData), Payload(borrowed));
    Ok(())
}
