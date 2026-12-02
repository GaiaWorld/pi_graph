//! 具体公共消费者：只验证借用模型与同步读取组合，不运行实现桩。
use graph_core::{AsyncNodeAccess, AsyncOutNeighbors, NodeRef};
use graph_query::{AsyncBfs, AsyncWalker};
use graph_storage::{SparseAsyncRead, SparseGraph, SparseNodeId};
use std::convert::Infallible;

// 两层 detour 各自恢复父位置，项目数据通过拥有型上下文向外传递。仅编译，不执行设计桩。
#[allow(dead_code)]
async fn nested_detour_projects(
    graph: &SparseGraph<Model<'_>, &'static str>,
    people: &[SparseNodeId],
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::{
        AsyncTraversalExt, EdgeDirection::Outgoing, NodePosition, QueryExt, TraversalExt, Traverser,
    };

    struct ProjectMatch {
        project: SparseNodeId,
        name: String,
    }
    type Match = Traverser<NodePosition<SparseNodeId>, (SparseNodeId, ProjectMatch)>;

    let follows = |label: &&str| *label == "follows";
    let created = |label: &&str| *label == "created";
    let matches: Vec<Match> = graph
        .query()
        .nodes_by_id(people.iter().copied())
        .detour(|view, person| {
            graph_query::seed(view, person)
                .edges(Outgoing, &follows)
                .target()
                .detour(|view, creator| {
                    graph_query::seed(view, creator)
                        .edges(Outgoing, &created)
                        .target()
                        .read_node_context(|project, ()| {
                            Ok(Some(ProjectMatch {
                                project: project.id(),
                                name: project.weight().name.to_owned(),
                            }))
                        })
                })
                .map_context(|creator, project| (creator.id, project))
        })
        .collect()?;
    for item in matches {
        let _row = (
            item.position.id,
            item.context.0,
            item.context.1.project,
            item.context.1.name,
        );
    }

    let view = SparseAsyncRead::new(graph);
    let no_error = |e: Infallible| match e {};
    let matches: Vec<Match> = require_send(
        view.query()
            .async_nodes_by_id(people.iter().copied())
            .async_detour(|view, person| {
                graph_query::async_seed(view, person)
                    .async_edges(Outgoing, &follows)
                    .async_target()
                    .async_detour(|view, creator| {
                        graph_query::async_seed(view, creator)
                            .async_edges(Outgoing, &created)
                            .async_target()
                            .async_read_node_context(
                                |project, ()| {
                                    Ok(Some(ProjectMatch {
                                        project: project.id(),
                                        name: project.weight().name.to_owned(),
                                    }))
                                },
                                no_error,
                            )
                    })
                    .async_map_context(|creator, project| (creator.id, project))
            })
            .collect_async(),
    )
    .await?;
    for item in matches {
        let _row = (
            item.position.id,
            item.context.0,
            item.context.1.project,
            item.context.1.name,
        );
    }
    Ok(())
}

#[allow(dead_code)]
async fn await_probe_and_fold_reads(
    graph: &SparseGraph<Model<'_>, ()>,
    prefix: &str,
) -> Result<Vec<String>, graph_query::TraversalError<Infallible>> {
    use graph_query::{AsyncTraversalExt, TraversalError};
    let view = SparseAsyncRead::new(graph);
    require_send(
        graph_query::query(&view)
            .async_all_nodes()
            .await_probe(|view, position, &()| {
                let id = position.id;
                async move {
                    view.node(id)
                        .await
                        .map_err(TraversalError::Execution)?
                        .ok_or(TraversalError::MissingNode)?;
                    Ok(())
                }
            })
            .await_fold(Vec::new(), |view, mut names, item| async move {
                let node = view
                    .node(item.position.id)
                    .await
                    .map_err(TraversalError::Execution)?
                    .ok_or(TraversalError::MissingNode)?;
                if node.weight().name.starts_with(prefix) {
                    names.push(node.weight().name.to_owned());
                }
                Ok(names)
            }),
    )
    .await
}

#[allow(dead_code)]
async fn await_control_reads_current_node(
    graph: &SparseGraph<Model<'_>, i32>,
    prefix: &str,
) -> Result<Option<String>, graph_query::TraversalError<Infallible>> {
    use graph_query::{AsyncTraversalExt, ResultControl, TraversalError};

    struct Found(String);
    let view = SparseAsyncRead::new(graph);
    let item = require_send(
        graph_query::query(&view)
            .async_all_nodes()
            .async_map_context(|_, ()| Found(String::new()))
            .await_control_results(|view, position, mut found| {
                let id = position.id;
                async move {
                    let node = view
                        .node(id)
                        .await
                        .map_err(TraversalError::Execution)?
                        .ok_or(TraversalError::MissingNode)?;
                    let name = node.weight().name;
                    if name.starts_with(prefix) {
                        found.0.push_str(name);
                        Ok((ResultControl::KeepAndStop, found))
                    } else {
                        Ok((ResultControl::Skip, found))
                    }
                }
            })
            .first_async(),
    )
    .await?;
    Ok(item.map(|item| item.context.0))
}

// 编译验收：借用的业务数据可参与评分，选择之后仍能从同一节点位置走边。
#[allow(dead_code)]
async fn best_node_then_walk(
    graph: &SparseGraph<Model<'_>, ()>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::{AsyncTraversalExt, TraversalExt};
    struct Score(usize);
    graph_query::query(graph)
        .all_nodes()
        .read_node_context(|node, ()| Ok(Some(Score(node.weight().name.len()))))
        .select_by(|candidate, best| candidate.context.0.cmp(&best.context.0))
        .map_context(|_, _| ())
        .out_edges()
        .target()
        .collect()?;
    let view = SparseAsyncRead::new(graph);
    require_send(
        graph_query::query(&view)
            .async_all_nodes()
            .async_read_node_context(
                |node, ()| Ok(Some(Score(node.weight().name.len()))),
                |e: Infallible| match e {},
            )
            .async_select_by(|candidate, best| candidate.context.0.cmp(&best.context.0))
            .async_map_context(|_, _| ())
            .async_out_edges()
            .async_target()
            .collect_async(),
    )
    .await?;
    Ok(())
}

// 仅编译：验证各终结方法的值类型、标准迭代器及异步 Send。
#[allow(dead_code)]
async fn walker_terminal_methods(
    graph: &SparseGraph<(), ()>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::{AsyncTraversalExt, NodePosition, TraversalExt, Traverser};
    type Item = Traverser<NodePosition<SparseNodeId>>;

    let nodes = || graph_query::query(graph).all_nodes();
    let _: Option<Item> = nodes().probe(|_, ()| {}).debug_results().first()?;
    let _: usize = nodes().fold(0, |count, _| count + 1)?;
    let _: Option<Item> = nodes().reduce(|left, _| left)?;
    let items = nodes().into_iter();
    let _: Vec<Item> = items.collect::<Result<_, _>>()?;

    let view = SparseAsyncRead::new(graph);
    let nodes = || graph_query::query(&view).async_all_nodes();
    let _: Option<Item> = require_send(
        nodes()
            .async_probe(|_, ()| {})
            .async_debug_results()
            .first_async(),
    )
    .await?;
    let _: usize = require_send(nodes().fold_async(0, |count, _| count + 1)).await?;
    let _: Option<Item> = require_send(nodes().reduce_async(|left, _| left)).await?;
    Ok(())
}

// 对照 graph-api 的 multi_step_example 和 detour_example；只做公共 API 编译验收。
#[allow(dead_code)]
async fn walker_guide_chains(
    graph: &SparseGraph<Model<'_>, &'static str>,
    people: Vec<SparseNodeId>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::{AsyncTraversalExt, EdgeDirection::Outgoing, QueryExt, TraversalExt};

    let follows = |label: &&str| *label == "follows";
    let created = |label: &&str| *label == "created";
    let _: Vec<String> = graph
        .query()
        .nodes_by_id(people.iter().copied())
        .edges(Outgoing, &follows)
        .target()
        .edges(Outgoing, &created)
        .target()
        .map_node(|project, ()| Ok(project.weight().name.to_owned()))
        .collect::<Result<_, _>>()?;
    let _: Vec<_> = graph
        .query()
        .nodes_by_id(people.iter().copied())
        .detour(|view, parent| {
            graph_query::seed(view, parent)
                .edges(Outgoing, &created)
                .target()
                .take(1)
        })
        .collect()?;

    let view = SparseAsyncRead::new(graph);
    let no_error = |e: Infallible| match e {};
    let _: Vec<String> = require_send(
        view.query()
            .async_nodes_by_id(people.iter().copied())
            .async_edges(Outgoing, &follows)
            .async_target()
            .async_edges(Outgoing, &created)
            .async_target()
            .async_map_node(|project, ()| Ok(project.weight().name.to_owned()), no_error)
            .collect_into_async(),
    )
    .await?;
    let _: Vec<_> = require_send(
        graph_query::query(&view)
            .async_nodes_by_id(people)
            .async_detour(|view, parent| {
                graph_query::async_seed(view, parent)
                    .async_edges(Outgoing, &created)
                    .async_target()
                    .async_take(1)
            })
            .collect_async(),
    )
    .await?;
    Ok(())
}

#[allow(dead_code)]
async fn control_mutates_owned_context(
    graph: &SparseGraph<Model<'_>, i32>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::{AsyncTraversalExt, ResultControl, TraversalExt};

    struct Name(String);
    let _: Vec<String> = graph_query::query(graph)
        .all_nodes()
        .read_node_context(|node, ()| Ok(Some(Name(node.weight().name.to_owned()))))
        .control_results(|_, name| {
            name.0.make_ascii_uppercase();
            if name.0.is_empty() {
                ResultControl::Skip
            } else {
                ResultControl::KeepAndStop
            }
        })
        .values(|item| item.context.0)
        .collect::<Result<_, _>>()?;
    let view = SparseAsyncRead::new(graph);
    let _: Vec<String> = require_send(
        graph_query::query(&view)
            .async_all_nodes()
            .async_read_node_context(
                |node, ()| Ok(Some(Name(node.weight().name.to_owned()))),
                |error: Infallible| match error {},
            )
            .async_control_results(|_, name| {
                name.0.make_ascii_uppercase();
                if name.0.is_empty() {
                    ResultControl::Skip
                } else {
                    ResultControl::KeepAndStop
                }
            })
            .async_values(|item| item.context.0)
            .collect_into_async(),
    )
    .await?;
    Ok(())
}

// 上下文拥有者无需 Clone；在分叉前输出其持有的值，边入口独立验证。
#[allow(dead_code)]
async fn explicit_context_snapshots(
    graph: &SparseGraph<Model<'_>, i32>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_core::EdgeRef;
    use graph_query::{AsyncTraversalExt, TraversalExt};
    struct Snapshot(String);
    let _: Vec<String> = graph_query::query(graph)
        .all_nodes()
        .push_node_context(|node, &()| Ok(Snapshot(node.weight().name.to_owned())))
        .mutate_node_context(|_, (_, snapshot)| {
            snapshot.0.push('!');
            Ok(())
        })
        .values(|item| item.context.1 .0)
        .collect::<Result<_, _>>()?;
    let _: Vec<i32> = graph_query::query(graph)
        .all_edges()
        .push_edge_context(|edge, &()| Ok(*edge.weight()))
        .mutate_edge_context(|edge, (_, weight)| {
            *weight = weight.saturating_add(*edge.weight());
            Ok(())
        })
        .values(|item| item.context.1)
        .collect::<Result<_, _>>()?;
    let view = SparseAsyncRead::new(graph);
    let no_error = |error: Infallible| match error {};
    let _: Vec<String> = require_send(
        graph_query::query(&view)
            .async_all_nodes()
            .async_push_node_context(
                |node, &()| Ok(Snapshot(node.weight().name.to_owned())),
                no_error,
            )
            .async_mutate_node_context(
                |_, (_, snapshot)| {
                    snapshot.0.push('!');
                    Ok(())
                },
                no_error,
            )
            .async_values(|item| item.context.1 .0)
            .collect_into_async(),
    )
    .await?;
    let _: Vec<i32> = require_send(
        graph_query::query(&view)
            .async_all_edges()
            .async_push_edge_context(|edge, &()| Ok(*edge.weight()), no_error)
            .async_mutate_edge_context(
                |edge, (_, weight)| {
                    *weight = weight.saturating_add(*edge.weight());
                    Ok(())
                },
                no_error,
            )
            .async_values(|item| item.context.1)
            .collect_into_async(),
    )
    .await?;
    Ok(())
}

// 子结果位置是边，detour 输出仍是父节点，且只转移子上下文。
#[allow(dead_code)]
async fn detour_parent_position(
    graph: &SparseGraph<Model<'_>, i32>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_core::EdgeRef;
    use graph_query::{AsyncTraversalExt, NodePosition, TraversalExt, Traverser};

    struct OwnedName(String);
    let _: Vec<Traverser<NodePosition<SparseNodeId>, OwnedName>> = graph_query::query(graph)
        .all_nodes()
        .read_node_context(|node, ()| Ok(Some(OwnedName(node.weight().name.to_owned()))))
        .detour(|view, parent| {
            graph_query::seed(view, parent)
                .read_node_context(|_, name| Ok(Some(name.0)))
                .out_edges()
                .read_edge_context(|edge, name| {
                    Ok(Some(OwnedName(format!("{name}:{}", edge.weight()))))
                })
        })
        .collect()?;
    let view = SparseAsyncRead::new(graph);
    let map_error = |e: Infallible| match e {};
    let _: Vec<Traverser<NodePosition<SparseNodeId>, OwnedName>> = require_send(
        graph_query::query(&view)
            .async_all_nodes()
            .async_read_node_context(
                |node, ()| Ok(Some(OwnedName(node.weight().name.to_owned()))),
                map_error,
            )
            .async_detour(|view, parent| {
                graph_query::async_seed(view, parent)
                    .async_read_node_context(|_, name| Ok(Some(name.0)), map_error)
                    .async_out_edges()
                    .async_read_edge_context(
                        |edge, name| Ok(Some(OwnedName(format!("{name}:{}", edge.weight())))),
                        map_error,
                    )
            })
            .collect_async(),
    )
    .await?;
    Ok(())
}

// 同步和异步共享同一个无 DSL 场景：找来源、按局部边条件移动、读取目标名称并去重。
#[allow(dead_code)]
fn target_names<'a>(
    graph: &SparseGraph<Model<'a>, i32>,
    prefix: &str,
    minimum: i32,
) -> Result<std::collections::BTreeSet<String>, graph_query::TraversalError<Infallible>> {
    use graph_query::{EdgeDirection, TraversalExt};

    let edge_matches = |weight: &i32| *weight >= minimum;
    graph_query::query(graph)
        .all_nodes()
        .filter_node(|node, ()| Ok(node.weight().name.starts_with(prefix)))
        .edges(EdgeDirection::Outgoing, &edge_matches)
        .limit_per_anchor(2)
        .target()
        .map_node(|node, ()| Ok(node.weight().name.to_owned()))
        .collect()
}

#[allow(dead_code)]
async fn mapped_edge_weights(
    graph: &SparseGraph<(), i32>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_core::EdgeRef;
    use graph_query::{AsyncTraversalExt, TraversalExt};

    let _: Vec<i32> = graph_query::query(graph)
        .all_edges()
        .map_edge(|edge, ()| Ok(*edge.weight()))
        .collect::<Result<_, _>>()?;
    let view = SparseAsyncRead::new(graph);
    let _: Vec<i32> = require_send(
        graph_query::query(&view)
            .async_all_edges()
            .async_map_edge(
                |edge, ()| Ok(*edge.weight()),
                |error: Infallible| match error {},
            )
            .collect_into_async(),
    )
    .await?;
    Ok(())
}

#[allow(dead_code)]
async fn async_target_names<'a>(
    graph: &SparseGraph<Model<'a>, i32>,
    prefix: &str,
    minimum: i32,
) -> Result<std::collections::BTreeSet<String>, graph_query::TraversalError<Infallible>> {
    use graph_query::{AsyncTraversalExt, EdgeDirection};

    let view = SparseAsyncRead::new(graph);
    let edge_matches = |weight: &i32| *weight >= minimum;
    let infallible = |error: Infallible| match error {};
    require_send(
        graph_query::query(&view)
            .async_all_nodes()
            .async_filter_node(
                |node, ()| Ok(node.weight().name.starts_with(prefix)),
                infallible,
            )
            .async_edges(EdgeDirection::Outgoing, &edge_matches)
            .limit_per_anchor(2)
            .async_target()
            .async_map_node(|node, ()| Ok(node.weight().name.to_owned()), infallible)
            .collect_into_async(),
    )
    .await
}

#[allow(dead_code)]
async fn translated_search<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    nodes: &[SparseNodeId],
    edges: &[graph_storage::SparseEdgeId],
    needle: &str,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::{AsyncTraversalExt, TraversalExt};
    let predicate = |model: &Model<'a>| model.name.contains(needle);
    let condition = graph_adaptor::IdentityIndependent::new(&predicate);
    let sync = graph_adaptor::MapIds::new(graph, NodeTable(nodes), EdgeTable(edges));
    graph_query::query(&sync)
        .nodes_by_query(&condition)
        .out_edges()
        .target()
        .collect()?;
    graph_query::query(&sync)
        .edges_by_query(&condition)
        .source()
        .collect()?;
    let _ids: Vec<PublicEdge> = graph_core::AdjacentEdgeSearch::search_adjacent_edges(
        &sync,
        PublicNode(0),
        graph_core::EdgeDirection::Both,
        &condition,
    )
    .map_err(graph_query::TraversalError::Execution)?
    .collect();
    let view = graph_adaptor::MapIds::new(
        SparseAsyncRead::new(graph),
        NodeTable(nodes),
        EdgeTable(edges),
    );
    require_send(
        graph_query::query(&view)
            .async_nodes_by_query(&condition)
            .async_out_edges()
            .async_target()
            .collect_async(),
    )
    .await?;
    require_send(
        graph_query::query(&view)
            .async_edges_by_query(&condition)
            .async_source()
            .collect_async(),
    )
    .await?;
    let mut cursor = require_send(graph_core::AsyncAdjacentEdgeSearch::search_adjacent_edges(
        &view,
        PublicNode(0),
        graph_core::EdgeDirection::Both,
        &condition,
    ))
    .await
    .map_err(graph_query::TraversalError::Execution)?;
    let _next: Option<PublicEdge> = require_send(graph_core::AsyncCursor::next(&mut cursor))
        .await
        .map_err(graph_query::TraversalError::Execution)?;
    Ok(())
}

// 不同于存储身份的外部类型，借用调用方映射表，不要求 Clone 策略或 static。
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PublicNode(usize);
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PublicEdge(usize);
struct NodeTable<'a>(&'a [SparseNodeId]);
struct EdgeTable<'a>(&'a [graph_storage::SparseEdgeId]);
impl graph_adaptor::IdMapping<SparseNodeId> for NodeTable<'_> {
    type External = PublicNode;
    fn to_external(&self, id: SparseNodeId) -> Option<PublicNode> {
        self.0
            .iter()
            .position(|candidate| *candidate == id)
            .map(PublicNode)
    }
    fn to_internal(&self, id: PublicNode) -> Option<SparseNodeId> {
        self.0.get(id.0).copied()
    }
}
impl graph_adaptor::IdMapping<graph_storage::SparseEdgeId> for EdgeTable<'_> {
    type External = PublicEdge;
    fn to_external(&self, id: graph_storage::SparseEdgeId) -> Option<PublicEdge> {
        self.0
            .iter()
            .position(|candidate| *candidate == id)
            .map(PublicEdge)
    }
    fn to_internal(&self, id: PublicEdge) -> Option<graph_storage::SparseEdgeId> {
        self.0.get(id.0).copied()
    }
}
#[allow(dead_code)]
async fn concrete_external_read<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    nodes: &[SparseNodeId],
    edges: &[graph_storage::SparseEdgeId],
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::{AsyncTraversalExt, TraversalExt};
    let view = graph_adaptor::MapIds::new(
        SparseAsyncRead::new(graph),
        NodeTable(nodes),
        EdgeTable(edges),
    );
    require_send(
        graph_query::query(&view)
            .async_nodes_by_id(vec![PublicNode(0)])
            .async_project_node_context::<NameProjection, _, _, _, _>(
                |p, ()| Ok::<_, Infallible>(p.get().map(str::to_owned)),
                |e: Infallible| match e {},
            )
            .async_in_edges()
            .async_project_edge_context::<NameProjection, _, _, _, _>(
                |p, name| Ok::<_, Infallible>(p.get().map(|v| (name, v.to_owned()))),
                |e: Infallible| match e {},
            )
            .async_source()
            .collect_async(),
    )
    .await?;
    if let Some(node) = require_send(graph_core::AsyncNodeAccess::node(&view, PublicNode(0)))
        .await
        .map_err(graph_query::TraversalError::Execution)?
    {
        let _external: PublicNode = graph_core::NodeRef::id(&node);
    }
    if let Some(edge) = require_send(graph_core::AsyncEdgeAccess::edge(&view, PublicEdge(0)))
        .await
        .map_err(graph_query::TraversalError::Execution)?
    {
        let _external: PublicEdge = graph_core::EdgeRef::id(&edge);
        let _source: PublicNode = graph_core::EdgeRef::source(&edge);
        let _target: PublicNode = graph_core::EdgeRef::target(&edge);
    }
    let sync = graph_adaptor::MapIds::new(graph, NodeTable(nodes), EdgeTable(edges));
    graph_query::query(&sync)
        .nodes_by_id(vec![PublicNode(0)])
        .project_node_context::<NameProjection, _, _, _>(|p, ()| {
            Ok::<_, Infallible>(p.get().map(str::to_owned))
        })
        .in_edges()
        .project_edge_context::<NameProjection, _, _, _>(|p, name| {
            Ok::<_, Infallible>(p.get().map(|v| (name, v.to_owned())))
        })
        .source()
        .collect()?;
    Ok(())
}

#[allow(dead_code)]
async fn async_translated_read<'a, NM, EM>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    nodes: NM,
    edges: EM,
    external: Vec<NM::External>,
) -> Result<(), graph_query::TraversalError<Infallible>>
where
    NM: graph_adaptor::IdMapping<SparseNodeId> + Sync,
    EM: graph_adaptor::IdMapping<graph_storage::SparseEdgeId> + Sync,
    NM::External: Send,
    EM::External: Send,
{
    use graph_query::AsyncTraversalExt;
    let view = graph_adaptor::MapIds::new(SparseAsyncRead::new(graph), nodes, edges);
    require_send(
        graph_query::query(&view)
            .async_nodes_by_id(external)
            .async_out_edges()
            .async_read_edge_context(
                |edge, ()| {
                    Ok::<_, Infallible>(Some(graph_core::EdgeRef::weight(edge).name.to_owned()))
                },
                |e: Infallible| match e {},
            )
            .async_target()
            .collect_async(),
    )
    .await?;
    require_send(graph_query::query(&view).async_all_nodes().collect_async()).await?;
    require_send(
        graph_query::query(&view)
            .async_all_edges()
            .async_source()
            .collect_async(),
    )
    .await?;
    let mut cursor = require_send(graph_core::AsyncEdgeIds::edge_ids(&view))
        .await
        .map_err(graph_query::TraversalError::Execution)?;
    if let Some(edge) = require_send(graph_core::AsyncCursor::next(&mut cursor))
        .await
        .map_err(graph_query::TraversalError::Execution)?
    {
        let _endpoints = require_send(graph_core::AsyncEdgeEndpoints::endpoints(&view, edge))
            .await
            .map_err(graph_query::TraversalError::Execution)?;
    }
    Ok(())
}

// 子图候选错误与属性读取错误真实异型；仅编译，不执行设计桩。
#[allow(dead_code)]
async fn async_mapped_adjacent_search<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    anchor: SparseNodeId,
    needle: &str,
    suffix: &str,
) -> Result<
    (),
    graph_adaptor::AsyncMappedSearchError<
        graph_adaptor::AdjacentCandidateError<
            graph_adaptor::SubgraphReadError<Infallible, Infallible>,
            graph_adaptor::SubgraphReadError<Infallible, Infallible>,
        >,
        Infallible,
        graph_storage::SparseEdgeId,
    >,
> {
    use graph_adaptor::GraphAdaptExt;
    use graph_core::{AsyncAdjacentEdgeSearch, AsyncCursor};
    let view = SparseAsyncRead::new(graph)
        .filter_nodes(|id| id == anchor)
        .async_map_nodes(|m: &Model<'a>| m.name.to_uppercase())
        .async_map_edges(|m: &Model<'a>| format!("{}{suffix}", m.name));
    let predicate = |value: &String| value.contains(needle);
    for direction in [
        graph_core::EdgeDirection::Outgoing,
        graph_core::EdgeDirection::Incoming,
        graph_core::EdgeDirection::Both,
    ] {
        let mut cursor =
            require_send(view.search_adjacent_edges(anchor, direction, &predicate)).await?;
        let _next = require_send(cursor.next()).await?;
    }
    Ok(())
}

#[allow(dead_code)]
async fn async_mapped_predicate_search<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    needle: &str,
    suffix: &str,
) {
    use graph_adaptor::GraphAdaptExt;
    use graph_query::AsyncTraversalExt;
    let view = SparseAsyncRead::new(graph)
        .async_map_nodes(|m: &Model<'a>| format!("{}{suffix}", m.name))
        .async_map_edges(|m: &Model<'a>| m.name.to_lowercase());
    let predicate = |value: &String| value.contains(needle);
    let _nodes = require_send(
        graph_query::query(&view)
            .async_nodes_by_query(&predicate)
            .collect_async(),
    )
    .await;
    let _edges = require_send(
        graph_query::query(&view)
            .async_edges_by_query(&predicate)
            .collect_async(),
    )
    .await;
    // 三种来源无需同型：类型层面保留候选/读取/缺失的区分。
    let _candidate: graph_adaptor::AsyncMappedSearchError<&str, u32, SparseNodeId> =
        graph_adaptor::AsyncMappedSearchError::Candidate(needle);
}

#[allow(dead_code)]
fn mapped_predicate_search<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    needle: &str,
) -> Result<
    (),
    graph_query::TraversalError<
        graph_adaptor::MappedSearchError<SparseNodeId, graph_storage::SparseEdgeId>,
    >,
> {
    use graph_adaptor::GraphAdaptExt;
    use graph_query::TraversalExt;
    let view = graph
        .map_nodes(|m: &Model<'a>| m.name.to_uppercase())
        .map_edges(|m: &Model<'a>| m.name.to_lowercase());
    let predicate = |value: &String| value.contains(needle);
    // 直接协议消费者：双映射后的边值及借用条件，覆盖三种方向入口。
    for direction in [
        graph_core::EdgeDirection::Outgoing,
        graph_core::EdgeDirection::Incoming,
        graph_core::EdgeDirection::Both,
    ] {
        for anchor in graph_core::NodeIds::node_ids(&view) {
            let _ids: Vec<_> = graph_core::AdjacentEdgeSearch::search_adjacent_edges(
                &view, anchor, direction, &predicate,
            )
            .map_err(graph_query::TraversalError::Execution)?
            .collect();
        }
    }
    graph_query::query(&view)
        .nodes_by_query(&predicate)
        .out_edges()
        .target()
        .collect()?;
    graph_query::query(&view)
        .edges_by_query(&predicate)
        .source()
        .collect()?;
    Ok(())
}

// 映射结果为独立拥有值，投影应来自结果而非原 Model。
struct ProjectedName {
    value: String,
}
impl graph_core::Project<NameProjection> for ProjectedName {
    type Output<'a>
        = &'a str
    where
        Self: 'a;
    fn project(&self) -> Option<&str> {
        Some(&self.value)
    }
}
#[allow(dead_code)]
fn mapped_value_projection<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<SparseNodeId>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_adaptor::GraphAdaptExt;
    use graph_query::TraversalExt;
    let view = graph
        .map_nodes(|m: &Model<'a>| ProjectedName {
            value: m.name.to_uppercase(),
        })
        .map_edges(|m: &Model<'a>| ProjectedName {
            value: m.name.to_lowercase(),
        });
    graph_query::query(&view)
        .nodes_by_id(ids)
        .project_node_context::<NameProjection, _, _, _>(|p, ()| {
            Ok::<_, Infallible>(p.get().map(str::to_owned))
        })
        .out_edges()
        .project_edge_context::<NameProjection, _, _, _>(|p, name| {
            Ok::<_, Infallible>(p.get().map(|edge| (name, edge.to_owned())))
        })
        .collect()?;
    Ok(())
}
#[allow(dead_code)]
async fn async_mapped_value_projection<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<SparseNodeId>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_adaptor::GraphAdaptExt;
    use graph_query::AsyncTraversalExt;
    let view = SparseAsyncRead::new(graph)
        .async_map_nodes(|m: &Model<'a>| ProjectedName {
            value: m.name.to_uppercase(),
        })
        .async_map_edges(|m: &Model<'a>| ProjectedName {
            value: m.name.to_lowercase(),
        });
    let query = graph_query::query(&view)
        .async_nodes_by_id(ids)
        .async_project_node_context::<NameProjection, _, _, _, _>(
            |p, ()| Ok::<_, Infallible>(p.get().map(str::to_owned)),
            |e: Infallible| match e {},
        )
        .async_out_edges()
        .async_project_edge_context::<NameProjection, _, _, _, _>(
            |p, name| Ok::<_, Infallible>(p.get().map(|edge| (name, edge.to_owned()))),
            |e: Infallible| match e {},
        );
    require_send(query.collect_async()).await?;
    Ok(())
}

#[allow(dead_code)]
async fn mapped_async_properties<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<SparseNodeId>,
    suffix: &str,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::AsyncTraversalExt;
    let view = graph_adaptor::MapNodes::new(SparseAsyncRead::new(graph), |model: &Model<'a>| {
        format!("{}{suffix}", model.name)
    });
    let query = graph_query::query(&view)
        .async_nodes_by_id(ids.clone())
        .await_node_context(
            |node, ()| async move {
                let text = node.weight();
                std::future::ready(()).await;
                Ok::<_, Infallible>(Some(text.to_owned()))
            },
            |e: Infallible| match e {},
        )
        .async_out_edges()
        .async_read_edge_context(
            |edge, name| {
                Ok::<_, Infallible>(Some((
                    name,
                    graph_core::EdgeRef::weight(edge).name.to_owned(),
                )))
            },
            |e: Infallible| match e {},
        );
    require_send(query.collect_async()).await?;
    let view = graph_adaptor::MapEdges::new(SparseAsyncRead::new(graph), |model: &Model<'a>| {
        format!("{}{suffix}", model.name)
    });
    let query = graph_query::query(&view)
        .async_nodes_by_id(ids)
        .async_read_node_context(
            |node, ()| Ok::<_, Infallible>(Some(node.weight().name.to_owned())),
            |e: Infallible| match e {},
        )
        .async_out_edges()
        .await_edge_context(
            |edge, name| async move {
                let text = graph_core::EdgeRef::weight(&edge);
                std::future::ready(()).await;
                Ok::<_, Infallible>(Some((
                    name,
                    text.to_owned(),
                    graph_core::EdgeRef::source(&edge),
                    graph_core::EdgeRef::target(&edge),
                )))
            },
            |e: Infallible| match e {},
        );
    require_send(query.collect_async()).await?;
    Ok(())
}

#[allow(dead_code)]
async fn mapped_async_topology<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    nodes: Vec<SparseNodeId>,
    edges: Vec<graph_storage::SparseEdgeId>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::AsyncTraversalExt;
    let view = graph_adaptor::MapNodes::new(SparseAsyncRead::new(graph), |model: &Model<'a>| {
        model.name.to_owned()
    });
    require_send(
        graph_query::query(&view)
            .async_nodes_by_id(nodes)
            .async_out_edges()
            .async_target()
            .collect_async(),
    )
    .await?;
    require_send(
        graph_query::query(&view)
            .async_all_edges()
            .async_source()
            .collect_async(),
    )
    .await?;
    let view = graph_adaptor::MapEdges::new(SparseAsyncRead::new(graph), |model: &Model<'a>| {
        model.name.to_owned()
    });
    require_send(
        graph_query::query(&view)
            .async_edges_by_id(edges)
            .async_source()
            .collect_async(),
    )
    .await?;
    require_send(
        graph_query::query(&view)
            .async_all_nodes()
            .async_in_edges()
            .async_target()
            .collect_async(),
    )
    .await?;
    Ok(())
}

#[allow(dead_code)]
async fn subgraph_async_edge_reads<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<graph_storage::SparseEdgeId>,
    selected: SparseNodeId,
) -> Result<(), graph_query::TraversalError<graph_adaptor::SubgraphReadError<Infallible, Infallible>>>
{
    use graph_adaptor::{GraphAdaptExt, SubgraphReadError};
    use graph_query::AsyncTraversalExt;
    let view = SparseAsyncRead::new(graph).filter_nodes(|id| id == selected);
    let query = graph_query::query(&view)
        .async_all_edges()
        .async_read_edge_context(
            |edge, ()| {
                Ok::<_, SubgraphReadError<Infallible, Infallible>>(Some(
                    graph_core::EdgeRef::weight(edge).name.to_owned(),
                ))
            },
            |e: Infallible| -> SubgraphReadError<Infallible, Infallible> { match e {} },
        );
    let query = graph_query::async_target_with_error(
        query,
        |e: Infallible| -> SubgraphReadError<Infallible, Infallible> { match e {} },
    );
    require_send(query.collect_async()).await?;
    let query = graph_query::query(&view)
        .async_edges_by_id(ids)
        .async_source();
    require_send(query.collect_async())
        .await
        .map_err(|error| match error {
            graph_query::TraversalError::Execution(e) => match e {},
            graph_query::TraversalError::MissingNode => graph_query::TraversalError::MissingNode,
            graph_query::TraversalError::MissingEdge => graph_query::TraversalError::MissingEdge,
            graph_query::TraversalError::MissingEdgeEndpoints => {
                graph_query::TraversalError::MissingEdgeEndpoints
            }
        })?;
    Ok(())
}

#[allow(dead_code)]
async fn subgraph_async_edges(
    graph: &SparseGraph<i32, i32>,
    selected: SparseNodeId,
    minimum: &i32,
) -> Result<
    (),
    graph_query::CountError<
        graph_query::TraversalError<graph_adaptor::SubgraphReadError<Infallible, Infallible>>,
    >,
> {
    use graph_adaptor::{GraphAdaptExt, SelectionIndependent};
    use graph_query::AsyncTraversalExt;
    let predicate = |weight: &i32| weight >= minimum;
    let condition = SelectionIndependent::new(&predicate);
    let view = SparseAsyncRead::new(graph).filter_nodes(|id| id == selected);
    require_send(graph_query::query(&view).async_all_edges().count_async()).await?;
    require_send(
        graph_query::query(&view)
            .async_edges_by_query(&condition)
            .count_async(),
    )
    .await?;
    let query = graph_query::query(&view).async_nodes_by_query(&condition);
    let query = graph_query::async_map_execution_error(
        query,
        |error: Infallible| -> graph_adaptor::SubgraphReadError<Infallible, Infallible> {
            match error {}
        },
    );
    require_send(
        query
            .async_edges(graph_query::EdgeDirection::Both, &condition)
            .count_async(),
    )
    .await?;
    Ok(())
}

#[allow(dead_code)]
async fn subgraph_async_nodes<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<SparseNodeId>,
    selected: SparseNodeId,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_adaptor::{GraphAdaptExt, SelectionIndependent};
    use graph_query::AsyncTraversalExt;
    let view = SparseAsyncRead::new(graph).filter_nodes(|id| id == selected);
    let query = graph_query::query(&view)
        .async_nodes_by_id(ids)
        .async_read_node_context(
            |node, ()| Ok::<_, Infallible>(Some(node.weight().name.to_owned())),
            |e: Infallible| match e {},
        );
    require_send(query.collect_async()).await?;
    require_send(graph_query::query(&view).async_all_nodes().collect_async()).await?;
    let predicate = |model: &Model<'a>| !model.name.is_empty();
    let condition = SelectionIndependent::new(&predicate);
    require_send(
        graph_query::query(&view)
            .async_nodes_by_query(&condition)
            .collect_async(),
    )
    .await?;
    Ok(())
}

#[allow(dead_code)]
async fn edge_filtered_async_reads<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    nodes: Vec<SparseNodeId>,
    edges: Vec<graph_storage::SparseEdgeId>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_adaptor::GraphAdaptExt;
    use graph_query::AsyncTraversalExt;
    let view = SparseAsyncRead::new(graph).filter_edges(|_| true);
    let query = graph_query::query(&view)
        .async_nodes_by_id(nodes)
        .async_read_node_context(
            |node, ()| Ok::<_, Infallible>(Some(node.weight().name.to_owned())),
            |e: Infallible| match e {},
        )
        .async_out_edges()
        .async_read_edge_context(
            |edge, name| {
                Ok::<_, Infallible>(Some((
                    name,
                    graph_core::EdgeRef::weight(edge).name.to_owned(),
                )))
            },
            |e: Infallible| match e {},
        )
        .async_target();
    require_send(query.collect_async()).await?;
    require_send(
        graph_query::query(&view)
            .async_all_nodes()
            .async_in_edges()
            .async_source()
            .collect_async(),
    )
    .await?;
    require_send(
        graph_query::query(&view)
            .async_all_edges()
            .async_target()
            .collect_async(),
    )
    .await?;
    require_send(
        graph_query::query(&view)
            .async_edges_by_id(edges)
            .async_source()
            .collect_async(),
    )
    .await?;
    Ok(())
}
#[allow(dead_code)]
async fn edge_filtered_search_to_endpoint(
    graph: &SparseGraph<i32, i32>,
    minimum: &i32,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_adaptor::{GraphAdaptExt, SelectionIndependent};
    use graph_query::AsyncTraversalExt;
    let predicate = |weight: &i32| weight >= minimum;
    let condition = SelectionIndependent::new(&predicate);
    let view = SparseAsyncRead::new(graph).filter_edges(|_| true);
    let query = graph_query::query(&view)
        .async_nodes_by_query(&condition)
        .async_edges(graph_query::EdgeDirection::Both, &condition)
        .async_read_edge_context(
            |edge, ()| Ok::<_, Infallible>(Some(*graph_core::EdgeRef::weight(edge))),
            |e: Infallible| match e {},
        )
        .async_target();
    require_send(query.collect_async()).await?;
    Ok(())
}

#[allow(dead_code)]
async fn async_edge_filtered_search(
    graph: &SparseGraph<i32, i32>,
    minimum: &i32,
) -> Result<(), graph_query::CountError<graph_query::TraversalError<Infallible>>> {
    use graph_adaptor::{DirectionIndependent, GraphAdaptExt, SelectionIndependent};
    use graph_query::AsyncTraversalExt;
    let predicate = |weight: &i32| weight >= minimum;
    let condition = SelectionIndependent::new(&predicate);
    let view = SparseAsyncRead::new(graph).filter_edges(|_| true);
    require_send(
        graph_query::query(&view)
            .async_nodes_by_query(&condition)
            .async_edges(graph_query::EdgeDirection::Both, &condition)
            .count_async(),
    )
    .await?;
    require_send(
        graph_query::query(&view)
            .async_edges_by_query(&condition)
            .count_async(),
    )
    .await?;
    let condition = DirectionIndependent::new(&condition);
    let view = view.reversed();
    require_send(
        graph_query::query(&view)
            .async_nodes_by_query(&condition)
            .async_edges(graph_query::EdgeDirection::Outgoing, &condition)
            .count_async(),
    )
    .await?;
    Ok(())
}

#[allow(dead_code)]
fn filtered_condition_queries(
    graph: &SparseGraph<i32, i32>,
    minimum: &i32,
    selected: SparseNodeId,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_adaptor::{DirectionIndependent, GraphAdaptExt, SelectionIndependent};
    use graph_query::TraversalExt;
    let predicate = |weight: &i32| weight >= minimum;
    let condition = SelectionIndependent::new(&predicate);
    let filtered = graph.filter_nodes(|id| id == selected);
    graph_query::query(&filtered)
        .nodes_by_query(&condition)
        .edges(graph_query::EdgeDirection::Both, &condition)
        .target()
        .collect()?;
    graph_query::query(&filtered)
        .edges_by_query(&condition)
        .source()
        .collect()?;
    let filtered = graph.filter_edges(|_| true);
    graph_query::query(&filtered)
        .nodes_by_query(&condition)
        .edges(graph_query::EdgeDirection::Outgoing, &condition)
        .target()
        .collect()?;
    graph_query::query(&filtered)
        .edges_by_query(&condition)
        .source()
        .collect()?;
    // 外层反向先去除方向包装，内层过滤再去除选择包装。
    let both = DirectionIndependent::new(&condition);
    let combined = filtered.reversed();
    graph_query::query(&combined)
        .nodes_by_query(&both)
        .edges(graph_query::EdgeDirection::Incoming, &both)
        .target()
        .collect()?;
    // 相反视图组合使用相反包装顺序。
    let direction = DirectionIndependent::new(&predicate);
    let both = SelectionIndependent::new(&direction);
    let combined = graph.reversed().filter_nodes(|id| id == selected);
    graph_query::query(&combined)
        .nodes_by_query(&both)
        .edges(graph_query::EdgeDirection::Both, &both)
        .target()
        .collect()?;
    Ok(())
}

#[allow(dead_code)]
fn reversed_condition_search(
    graph: &SparseGraph<i32, i32>,
    minimum: &i32,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_adaptor::{DirectionIndependent, GraphAdaptExt};
    use graph_query::TraversalExt;
    let predicate = |weight: &i32| weight >= minimum;
    let condition = DirectionIndependent::new(&predicate);
    let view = graph.reversed();
    graph_query::query(&view)
        .nodes_by_query(&condition)
        .edges(graph_query::EdgeDirection::Outgoing, &condition)
        .target()
        .collect()?;
    graph_query::query(&view)
        .edges_by_query(&condition)
        .source()
        .collect()?;
    Ok(())
}
#[allow(dead_code)]
async fn async_reversed_condition_search(
    graph: &SparseGraph<i32, i32>,
    minimum: &i32,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_adaptor::{DirectionIndependent, GraphAdaptExt};
    use graph_query::AsyncTraversalExt;
    let predicate = |weight: &i32| weight >= minimum;
    let condition = DirectionIndependent::new(&predicate);
    let view = SparseAsyncRead::new(graph).reversed();
    require_send(
        graph_query::query(&view)
            .async_nodes_by_query(&condition)
            .async_edges(graph_query::EdgeDirection::Incoming, &condition)
            .async_target()
            .collect_async(),
    )
    .await?;
    require_send(
        graph_query::query(&view)
            .async_edges_by_query(&condition)
            .async_source()
            .collect_async(),
    )
    .await?;
    Ok(())
}

#[allow(dead_code)]
fn reversed_edge_projection<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<graph_storage::SparseEdgeId>,
) -> Result<Vec<String>, graph_query::TraversalError<Infallible>> {
    use graph_adaptor::GraphAdaptExt;
    use graph_query::TraversalExt;
    let view = graph.reversed();
    graph_query::query(&view)
        .edges_by_id(ids)
        .project_edge_context::<NameProjection, _, _, _>(|projection, ()| {
            Ok::<_, Infallible>(projection.get().map(str::to_owned))
        })
        .values(|item| item.context)
        .collect()
}
#[allow(dead_code)]
async fn reversed_async_edge_projection<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<graph_storage::SparseEdgeId>,
) -> Result<Vec<String>, graph_query::TraversalError<Infallible>> {
    use graph_adaptor::GraphAdaptExt;
    use graph_query::AsyncTraversalExt;
    let view = SparseAsyncRead::new(graph).reversed();
    let values = graph_query::query(&view)
        .async_edges_by_id(ids)
        .async_project_edge_context::<NameProjection, _, _, _, _>(
            |projection, ()| Ok::<_, Infallible>(projection.get().map(str::to_owned)),
            |error: Infallible| match error {},
        )
        .async_values(|item| item.context);
    require_send(values.collect_into_async()).await
}

#[allow(dead_code)]
async fn reversed_async_properties<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<SparseNodeId>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_adaptor::GraphAdaptExt;
    use graph_query::AsyncTraversalExt;
    let view = SparseAsyncRead::new(graph).reversed();
    let query = graph_query::query(&view)
        .async_nodes_by_id(ids)
        .async_read_node_context(
            |node, ()| Ok::<_, Infallible>(Some(node.weight().name.to_owned())),
            |error: Infallible| match error {},
        )
        .async_out_edges()
        .await_edge_context(
            |edge, name| async move {
                let source = graph_core::EdgeRef::source(&edge);
                let target = graph_core::EdgeRef::target(&edge);
                let weight = graph_core::EdgeRef::weight(&edge);
                std::future::ready(()).await;
                Ok::<_, Infallible>(Some((name, source, target, weight.name.to_owned())))
            },
            |error: Infallible| match error {},
        );
    require_send(query.collect_async()).await?;
    Ok(())
}

#[allow(dead_code)]
async fn reversed_async_topology<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    nodes: Vec<SparseNodeId>,
    edges: Vec<graph_storage::SparseEdgeId>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_adaptor::GraphAdaptExt;
    use graph_query::AsyncTraversalExt;
    let view = SparseAsyncRead::new(graph).reversed();
    require_send(
        graph_query::query(&view)
            .async_nodes_by_id(nodes)
            .async_out_edges()
            .async_target()
            .collect_async(),
    )
    .await?;
    require_send(
        graph_query::query(&view)
            .async_all_nodes()
            .async_in_edges()
            .async_source()
            .collect_async(),
    )
    .await?;
    require_send(
        graph_query::query(&view)
            .async_all_edges()
            .async_target()
            .collect_async(),
    )
    .await?;
    require_send(
        graph_query::query(&view)
            .async_edges_by_id(edges)
            .async_source()
            .collect_async(),
    )
    .await?;
    Ok(())
}

#[allow(dead_code)]
fn remaining_adapted_node_ids<'a, NM, EM>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<SparseNodeId>,
    external: Vec<NM::External>,
    nodes: NM,
    edges: EM,
) -> Result<(), graph_query::TraversalError<Infallible>>
where
    NM: graph_adaptor::IdMapping<SparseNodeId>,
    EM: graph_adaptor::IdMapping<graph_storage::SparseEdgeId>,
{
    use graph_adaptor::GraphAdaptExt;
    use graph_query::TraversalExt;
    // 使用具体拥有型映射，存在性不依赖 mapper 能否提供节点属性访问。
    let mapped = graph_adaptor::MapNodes::new(graph, |model: &Model<'a>| model.name.to_owned());
    graph_query::query(&mapped)
        .nodes_by_id(ids.clone())
        .out_edges()
        .target()
        .collect()?;
    let mapped = graph_adaptor::MapEdges::new(graph, |model: &Model<'a>| model.name.to_owned());
    graph_query::query(&mapped)
        .nodes_by_id(ids)
        .out_edges()
        .target()
        .collect()?;
    let mapped = graph.map_ids(nodes, edges);
    graph_query::query(&mapped)
        .nodes_by_id(external)
        .out_edges()
        .target()
        .collect()?;
    Ok(())
}
#[allow(dead_code)]
fn adapted_node_ids<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<SparseNodeId>,
    selected: SparseNodeId,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_adaptor::GraphAdaptExt;
    use graph_query::TraversalExt;
    let reversed = graph.reversed();
    graph_query::query(&reversed)
        .nodes_by_id(ids.clone())
        .out_edges()
        .target()
        .collect()?;
    let filtered = graph.filter_edges(|_| true);
    graph_query::query(&filtered)
        .nodes_by_id(ids.clone())
        .out_edges()
        .target()
        .collect()?;
    let filtered = graph.filter_nodes(|id| id == selected);
    graph_query::query(&filtered)
        .nodes_by_id(ids.clone())
        .out_edges()
        .target()
        .collect()?;
    let combined = filtered.reversed();
    graph_query::query(&combined)
        .nodes_by_id(ids)
        .out_edges()
        .target()
        .collect()?;
    Ok(())
}

// 组合视图必须作为查询固定视图；全图/边 ID 源不能绕到未过滤的源图。
#[allow(dead_code)]
fn adapted_identity_sources<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    edges: Vec<graph_storage::SparseEdgeId>,
    selected: SparseNodeId,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_adaptor::GraphAdaptExt;
    use graph_query::TraversalExt;
    let reversed = graph.reversed();
    graph_query::query(&reversed)
        .all_nodes()
        .out_edges()
        .target()
        .collect()?;
    graph_query::query(&reversed)
        .edges_by_id(edges.clone())
        .source()
        .collect()?;
    let filtered = graph.filter_nodes(|id| id == selected);
    graph_query::query(&filtered)
        .all_nodes()
        .out_edges()
        .target()
        .collect()?;
    graph_query::query(&filtered)
        .edges_by_id(edges.clone())
        .source()
        .collect()?;
    let filtered = graph.filter_edges(|_| true);
    graph_query::query(&filtered)
        .all_edges()
        .target()
        .collect()?;
    graph_query::query(&filtered)
        .edges_by_id(edges)
        .source()
        .collect()?;
    Ok(())
}

#[allow(dead_code)]
async fn async_all_builder<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::AsyncTraversalExt;
    let view = SparseAsyncRead::new(graph);
    require_send(
        graph_query::query(&view)
            .async_all_nodes()
            .async_out_edges()
            .async_target()
            .collect_async(),
    )
    .await?;
    require_send(
        graph_query::query(&view)
            .async_all_edges()
            .async_source()
            .collect_async(),
    )
    .await?;
    Ok(())
}

#[allow(dead_code)]
fn edge_id_builder<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<graph_storage::SparseEdgeId>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::TraversalExt;
    graph_query::query(graph)
        .edges_by_id(ids)
        .target()
        .collect()?;
    Ok(())
}
#[allow(dead_code)]
async fn async_edge_id_builder<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<graph_storage::SparseEdgeId>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::AsyncTraversalExt;
    let view = SparseAsyncRead::new(graph);
    require_send(
        graph_query::query(&view)
            .async_edges_by_id(ids)
            .async_source()
            .collect_async(),
    )
    .await?;
    Ok(())
}

#[allow(dead_code)]
fn all_identity_builder<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::TraversalExt;
    graph_query::query(graph)
        .all_nodes()
        .out_edges()
        .target()
        .collect()?;
    graph_query::query(graph).all_edges().source().collect()?;
    Ok(())
}
// 枚举起点无需 NodePresence、属性访问或搜索能力。
#[allow(dead_code)]
fn all_nodes_minimal<G: graph_core::NodeIds + ?Sized>(
    graph: &G,
) -> Result<usize, graph_query::CountError<graph_query::TraversalError<Infallible>>> {
    graph_query::count(graph_query::query(graph).all_nodes())
}
#[allow(dead_code)]
fn all_edges_minimal<G: graph_core::EdgeIds + ?Sized>(
    graph: &G,
) -> Result<usize, graph_query::CountError<graph_query::TraversalError<Infallible>>> {
    graph_query::count(graph_query::query(graph).all_edges())
}

#[allow(dead_code)]
fn builder_node_condition(
    graph: &SparseGraph<i32, ()>,
    minimum: &i32,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::TraversalExt;
    let condition = |weight: &i32| weight >= minimum;
    graph_query::query(graph)
        .nodes_by_query(&condition)
        .collect()?;
    Ok(())
}
#[allow(dead_code)]
async fn async_builder_node_condition(
    graph: &SparseGraph<i32, ()>,
    minimum: &i32,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::AsyncTraversalExt;
    let view = SparseAsyncRead::new(graph);
    let condition = |weight: &i32| weight >= minimum;
    require_send(
        graph_query::query(&view)
            .async_nodes_by_query(&condition)
            .collect_async(),
    )
    .await?;
    Ok(())
}

// 仅有节点身份能力的泛型视图也能使用 builder，不要求搜索、属性访问或边能力。
#[allow(dead_code)]
fn presence_only_builder<G: graph_core::NodePresence + ?Sized>(
    view: &G,
    ids: Vec<G::NodeId>,
) -> Result<usize, graph_query::CountError<graph_query::TraversalError<Infallible>>> {
    graph_query::count(graph_query::query(view).nodes_by_id(ids))
}

#[allow(dead_code)]
fn builder_contract(
    graph: &SparseGraph<(), i32>,
    ids: Vec<SparseNodeId>,
    minimum: &i32,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::TraversalExt;
    let condition = |weight: &i32| weight >= minimum;
    // 临时 builder 被释放后，查询仍只借原视图。
    let query = graph_query::query(graph).nodes_by_id(ids);
    query.out_edges().collect()?;
    graph_query::query(graph)
        .edges_by_query(&condition)
        .collect()?;
    Ok(())
}
#[allow(dead_code)]
async fn async_builder_contract(
    graph: &SparseGraph<(), i32>,
    ids: Vec<SparseNodeId>,
    minimum: &i32,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::AsyncTraversalExt;
    let view = SparseAsyncRead::new(graph);
    let condition = |weight: &i32| weight >= minimum;
    let query = graph_query::query(&view).async_nodes_by_id(ids);
    require_send(query.async_out_edges().collect_async()).await?;
    require_send(
        graph_query::query(&view)
            .async_edges_by_query(&condition)
            .collect_async(),
    )
    .await?;
    Ok(())
}

// 刻意禁止 Unpin，验证桥接未对输入查询增加 Unpin 约束；不是执行实现桩的测试。
struct NonUnpinQuery<T> {
    upstream: T,
    _pin: std::marker::PhantomPinned,
}
impl<T: graph_query::AsyncTraversal> graph_query::AsyncTraversal for NonUnpinQuery<T> {
    type Position = T::Position;
    type Context = T::Context;
    type Error = T::Error;
    fn next(
        &mut self,
    ) -> impl std::future::Future<
        Output = Result<Option<graph_query::Traverser<T::Position, T::Context>>, T::Error>,
    > + Send {
        self.upstream.next()
    }
}
#[allow(dead_code)]
async fn non_unpin_stream_contract<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<SparseNodeId>,
    suffix: &str,
) {
    let view = SparseAsyncRead::new(graph);
    let query = NonUnpinQuery {
        upstream: graph_query::async_nodes_by_id(&view, ids.clone().into_iter()),
        _pin: std::marker::PhantomPinned,
    };
    let mut stream = graph_query::traversal_stream(query);
    let _ = require_send(std::future::poll_fn(|cx| {
        futures_core::Stream::poll_next(std::pin::Pin::new(&mut stream), cx)
    }))
    .await;
    let query = NonUnpinQuery {
        upstream: graph_query::async_nodes_by_id(&view, ids.into_iter()),
        _pin: std::marker::PhantomPinned,
    };
    let values = graph_query::await_values(query, |item| async move {
        std::future::ready(()).await;
        Ok::<_, graph_query::TraversalError<Infallible>>((item.position.id, suffix))
    });
    let mut stream = graph_query::await_values_stream(values);
    let _ = require_send(std::future::poll_fn(|cx| {
        futures_core::Stream::poll_next(std::pin::Pin::new(&mut stream), cx)
    }))
    .await;
}

// 普通及可失败业务值流：保留外部借用，走标准 Stream 而非私有 next。
#[allow(dead_code)]
async fn mapped_standard_stream_contract<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<SparseNodeId>,
    suffix: &str,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::AsyncTraversalExt;
    let view = SparseAsyncRead::new(graph);
    let values = graph_query::async_nodes_by_id(&view, ids.clone().into_iter())
        .async_values(|item| (item.position.id, suffix));
    let mut stream = graph_query::values_stream(values);
    let _: Option<Result<(SparseNodeId, &str), graph_query::TraversalError<Infallible>>> =
        require_send(std::future::poll_fn(|cx| {
            futures_core::Stream::poll_next(std::pin::Pin::new(&mut stream), cx)
        }))
        .await;
    let values = graph_query::async_nodes_by_id(&view, ids.into_iter()).async_try_values(|item| {
        Ok::<_, graph_query::TraversalError<Infallible>>((item.position.id, suffix))
    });
    let mut stream = graph_query::try_values_stream(values);
    let _: Option<Result<(SparseNodeId, &str), graph_query::TraversalError<Infallible>>> =
        require_send(std::future::poll_fn(|cx| {
            futures_core::Stream::poll_next(std::pin::Pin::new(&mut stream), cx)
        }))
        .await;
    Ok(())
}

// 标准 Stream 实际轮询消费者，Future 仅借会话，不添加运行时依赖。
#[allow(dead_code)]
async fn standard_stream_contract<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<SparseNodeId>,
    suffix: &str,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::AsyncTraversalExt;
    let view = SparseAsyncRead::new(graph);
    let mut stream = graph_query::async_nodes_by_id(&view, ids.clone().into_iter()).into_stream();
    let _ = require_send(std::future::poll_fn(|cx| {
        futures_core::Stream::poll_next(std::pin::Pin::new(&mut stream), cx)
    }))
    .await;
    let query =
        graph_query::async_nodes_by_id(&view, ids.into_iter()).await_values(|item| async move {
            std::future::ready(()).await;
            Ok::<_, graph_query::TraversalError<Infallible>>((item.position.id, suffix))
        });
    let mut stream = graph_query::await_values_stream(query);
    let _ = require_send(std::future::poll_fn(|cx| {
        futures_core::Stream::poll_next(std::pin::Pin::new(&mut stream), cx)
    }))
    .await;
    Ok(())
}

#[allow(dead_code)]
async fn await_business_values<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<SparseNodeId>,
    suffix: &str,
) -> Result<Vec<String>, graph_query::TraversalError<Infallible>> {
    use graph_query::AsyncTraversalExt;
    let view = SparseAsyncRead::new(graph);
    let values = graph_query::async_nodes_by_id(&view, ids.into_iter())
        .async_project_node_context::<NameProjection, _, _, _, _>(
            |projection, ()| Ok::<_, Infallible>(projection.get().map(str::to_owned)),
            |error: Infallible| match error {},
        )
        .await_values(|item| async move {
            let name = item.context;
            std::future::ready(()).await;
            Ok::<_, graph_query::TraversalError<Infallible>>(format!("{name}{suffix}"))
        });
    require_send(values.collect_into_async()).await
}

#[allow(dead_code)]
fn fallible_values<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<SparseNodeId>,
    suffix: &str,
) -> Result<Vec<String>, graph_query::TraversalError<Infallible>> {
    use graph_query::TraversalExt;
    graph_query::nodes_by_id(graph, ids.into_iter())
        .project_node_context::<NameProjection, _, _, _>(|projection, ()| {
            Ok::<_, Infallible>(projection.get().map(str::to_owned))
        })
        .try_values(|item| {
            if item.context.is_empty() {
                Err(graph_query::TraversalError::MissingNode)
            } else {
                Ok(format!("{}{suffix}", item.context))
            }
        })
        .collect()
}
#[allow(dead_code)]
async fn async_fallible_values<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<SparseNodeId>,
    suffix: &str,
) -> Result<Vec<String>, graph_query::TraversalError<Infallible>> {
    use graph_query::AsyncTraversalExt;
    let view = SparseAsyncRead::new(graph);
    let values = graph_query::async_nodes_by_id(&view, ids.into_iter())
        .async_project_node_context::<NameProjection, _, _, _, _>(
            |projection, ()| Ok::<_, Infallible>(projection.get().map(str::to_owned)),
            |error: Infallible| match error {},
        )
        .async_try_values(|item| {
            if item.context.is_empty() {
                Err(graph_query::TraversalError::MissingNode)
            } else {
                Ok(format!("{}{suffix}", item.context))
            }
        });
    require_send(values.collect_into_async()).await
}

#[allow(dead_code)]
fn projected_business_values<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<SparseNodeId>,
) -> Result<std::collections::VecDeque<String>, graph_query::TraversalError<Infallible>> {
    use graph_query::TraversalExt;
    graph_query::nodes_by_id(graph, ids.into_iter())
        .project_node_context::<NameProjection, _, _, _>(|projection, ()| {
            Ok::<_, Infallible>(projection.get().map(str::to_owned))
        })
        .values(|item| item.context)
        .collect::<Result<std::collections::VecDeque<_>, _>>()
}
#[allow(dead_code)]
async fn async_projected_business_values<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<SparseNodeId>,
) -> Result<std::collections::VecDeque<String>, graph_query::TraversalError<Infallible>> {
    use graph_query::AsyncTraversalExt;
    let view = SparseAsyncRead::new(graph);
    let values = graph_query::async_nodes_by_id(&view, ids.into_iter())
        .async_project_node_context::<NameProjection, _, _, _, _>(
            |projection, ()| Ok::<_, Infallible>(projection.get().map(str::to_owned)),
            |error: Infallible| match error {},
        )
        .async_values(|item| item.context);
    require_send(values.collect_into_async()).await
}

#[allow(dead_code)]
fn collect_projection_queue<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<SparseNodeId>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::TraversalExt;
    let _: std::collections::VecDeque<_> = graph_query::nodes_by_id(graph, ids.into_iter())
        .project_node_context::<NameProjection, _, _, _>(|projection, ()| {
            Ok::<_, Infallible>(projection.get().map(str::to_owned))
        })
        .collect_into()?;
    Ok(())
}
#[allow(dead_code)]
async fn async_collect_projection_queue<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<SparseNodeId>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::AsyncTraversalExt;
    let view = SparseAsyncRead::new(graph);
    let query = graph_query::async_nodes_by_id(&view, ids.into_iter())
        .async_project_node_context::<NameProjection, _, _, _, _>(
            |projection, ()| Ok::<_, Infallible>(projection.get().map(str::to_owned)),
            |error: Infallible| match error {},
        );
    let _: std::collections::VecDeque<_> = require_send(query.collect_into_async()).await?;
    Ok(())
}

#[allow(dead_code)]
fn dedicated_projection<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<SparseNodeId>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::TraversalExt;
    graph_query::nodes_by_id(graph, ids.into_iter())
        .project_node_context::<NameProjection, _, _, _>(|name, ()| {
            Ok::<_, Infallible>(name.get().map(str::to_owned))
        })
        .out_edges()
        .project_edge_context::<NameProjection, _, _, _>(|edge_name, name| {
            Ok::<_, Infallible>(edge_name.get().map(|value| (name, value.to_owned())))
        })
        .collect()?;
    Ok(())
}
#[allow(dead_code)]
async fn async_dedicated_projection<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<SparseNodeId>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::AsyncTraversalExt;
    let view = SparseAsyncRead::new(graph);
    let query = graph_query::async_nodes_by_id(&view, ids.into_iter())
        .async_project_node_context::<NameProjection, _, _, _, _>(
            |name, ()| Ok::<_, Infallible>(name.get().map(str::to_owned)),
            |error: Infallible| match error {},
        )
        .async_out_edges()
        .async_project_edge_context::<NameProjection, _, _, _, _>(
            |edge_name, name| {
                Ok::<_, Infallible>(edge_name.get().map(|value| (name, value.to_owned())))
            },
            |error: Infallible| match error {},
        );
    require_send(query.collect_async()).await?;
    Ok(())
}

#[allow(dead_code)]
fn fluent_element_filter<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<SparseNodeId>,
    wanted: &str,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::TraversalExt;
    graph_query::nodes_by_id(graph, ids.into_iter())
        .filter_node(|node, ()| Ok::<_, Infallible>(node.weight().name == wanted))
        .out_edges()
        .filter_edge(|edge, ()| {
            Ok::<_, Infallible>(graph_core::EdgeRef::weight(edge).name == wanted)
        })
        .collect()?;
    Ok(())
}
#[allow(dead_code)]
async fn async_fluent_element_filter<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<SparseNodeId>,
    wanted: &str,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::AsyncTraversalExt;
    let view = SparseAsyncRead::new(graph);
    let query = graph_query::async_nodes_by_id(&view, ids.into_iter())
        .async_filter_node(
            |node, ()| Ok::<_, Infallible>(node.weight().name == wanted),
            |error: Infallible| match error {},
        )
        .async_out_edges()
        .async_filter_edge(
            |edge, ()| Ok::<_, Infallible>(graph_core::EdgeRef::weight(edge).name == wanted),
            |error: Infallible| match error {},
        );
    require_send(query.collect_async()).await?;
    Ok(())
}

// 真正跨 await 持有访问对象和借用投影；不要求模型 Clone/static 或上下文 Clone。
#[allow(dead_code)]
async fn await_owned_element_projection<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<SparseNodeId>,
    suffix: &str,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::AsyncTraversalExt;
    let view = SparseAsyncRead::new(graph);
    let query = graph_query::async_nodes_by_id(&view, ids.into_iter())
        .await_node_context(
            |node, ()| async move {
                let projected = graph_core::Project::<NameProjection>::project(&node);
                std::future::ready(()).await;
                Ok::<_, Infallible>(projected.map(|name| format!("{name}{suffix}")))
            },
            |error: Infallible| match error {},
        )
        .async_out_edges()
        .await_edge_context(
            |edge, name| async move {
                let projected = graph_core::Project::<NameProjection>::project(&edge);
                std::future::ready(()).await;
                Ok::<_, Infallible>(projected.map(|edge_name| (name, edge_name.to_owned())))
            },
            |error: Infallible| match error {},
        );
    require_send(query.collect_async()).await?;
    Ok(())
}

// Project 在直接元素回调中使用；输出复制到拥有型 String，不延长访问对象借用。
struct NameProjection;
impl graph_core::Project<NameProjection> for Model<'_> {
    type Output<'a>
        = &'a str
    where
        Self: 'a;
    fn project(&self) -> Option<&str> {
        Some(self.name)
    }
}
#[allow(dead_code)]
fn fluent_read_projection<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<SparseNodeId>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::TraversalExt;
    graph_query::nodes_by_id(graph, ids.into_iter())
        .read_node_context(|node, ()| {
            Ok::<_, Infallible>(
                graph_core::Project::<NameProjection>::project(node).map(str::to_owned),
            )
        })
        .out_edges()
        .read_edge_context(|edge, name| {
            Ok::<_, Infallible>(
                graph_core::Project::<NameProjection>::project(edge)
                    .map(|edge_name| (name, edge_name.to_owned())),
            )
        })
        .collect()?;
    Ok(())
}
#[allow(dead_code)]
async fn async_fluent_read_projection<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<SparseNodeId>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::AsyncTraversalExt;
    let view = SparseAsyncRead::new(graph);
    let query = graph_query::async_nodes_by_id(&view, ids.into_iter())
        .async_read_node_context(
            |node, ()| {
                Ok::<_, Infallible>(
                    graph_core::Project::<NameProjection>::project(node).map(str::to_owned),
                )
            },
            |error: Infallible| match error {},
        )
        .async_out_edges()
        .async_read_edge_context(
            |edge, name| {
                Ok::<_, Infallible>(
                    graph_core::Project::<NameProjection>::project(edge)
                        .map(|edge_name| (name, edge_name.to_owned())),
                )
            },
            |error: Infallible| match error {},
        );
    require_send(query.collect_async()).await?;
    Ok(())
}

#[allow(dead_code)]
fn read_element_context<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<SparseNodeId>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    let query = graph_query::read_node_context(
        graph_query::nodes_by_id(graph, ids.into_iter()),
        |node, ()| Ok::<_, Infallible>(Some(node.weight().name.to_owned())),
    );
    let query = graph_query::read_edge_context(graph_query::out_edges(query), |edge, name| {
        Ok::<_, Infallible>(Some((
            name,
            graph_core::EdgeRef::weight(edge).name.to_owned(),
        )))
    });
    graph_query::collect(query)?;
    Ok(())
}
#[allow(dead_code)]
async fn async_read_element_context<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    ids: Vec<SparseNodeId>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    let view = SparseAsyncRead::new(graph);
    let query = graph_query::async_read_node_context(
        graph_query::async_nodes_by_id(&view, ids.into_iter()),
        |node, ()| Ok::<_, Infallible>(Some(node.weight().name.to_owned())),
        |error: Infallible| match error {},
    );
    let query = graph_query::async_read_edge_context(
        graph_query::async_out_edges(query),
        |edge, name| {
            Ok::<_, Infallible>(Some((
                name,
                graph_core::EdgeRef::weight(edge).name.to_owned(),
            )))
        },
        |error: Infallible| match error {},
    );
    require_send(graph_query::collect_async(query)).await?;
    Ok(())
}

#[allow(dead_code)]
fn sparse_condition_edges(
    graph: &SparseGraph<(), i32>,
    ids: Vec<SparseNodeId>,
    minimum: &i32,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::TraversalExt;
    let condition = |weight: &i32| weight >= minimum;
    graph_query::nodes_by_id(graph, ids.into_iter())
        .edges(graph_query::EdgeDirection::Both, &condition)
        .target()
        .collect()?;
    Ok(())
}
#[allow(dead_code)]
async fn sparse_async_condition_edges(
    graph: &SparseGraph<(), i32>,
    ids: Vec<SparseNodeId>,
    minimum: &i32,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::AsyncTraversalExt;
    let view = SparseAsyncRead::new(graph);
    let condition = |weight: &i32| weight >= minimum;
    let result = graph_query::async_nodes_by_id(&view, ids.into_iter())
        .async_edges(graph_query::EdgeDirection::Both, &condition)
        .async_target()
        .collect_async();
    require_send(result).await?;
    Ok(())
}

// 泛型后端消费者：入口约束满足时可接端点、收集，不只构造不可推进的对象。
#[allow(dead_code)]
fn adjacent_chain<'g, G, Q, T, E>(
    query: T,
    condition: &'g Q,
) -> Result<(), graph_query::TraversalError<E>>
where
    G: graph_query::AdjacentEdgeSearch<Q> + graph_core::EdgeEndpoints + ?Sized + 'g,
    Q: ?Sized + 'g,
    T: graph_query::Traversal<
            Position = graph_query::NodePosition<G::NodeId>,
            Error = graph_query::TraversalError<E>,
        > + graph_query::TraversalView<'g, Graph = G>,
    T::Context: Clone,
    E: From<<G as graph_query::AdjacentEdgeSearch<Q>>::Error>,
{
    use graph_query::TraversalExt;
    query
        .edges_with_error(graph_query::EdgeDirection::Both, condition, E::from)
        .target()
        .collect()?;
    Ok(())
}

#[allow(dead_code)]
async fn async_adjacent_chain<'g, G, Q, T, E>(
    query: T,
    condition: &'g Q,
) -> Result<(), graph_query::TraversalError<E>>
where
    G: graph_query::AsyncAdjacentEdgeSearch<Q> + graph_core::AsyncEdgeEndpoints + ?Sized + 'g,
    Q: ?Sized + Sync + 'g,
    T: graph_query::AsyncTraversal<
            Position = graph_query::NodePosition<G::NodeId>,
            Error = graph_query::TraversalError<E>,
        > + graph_query::TraversalView<'g, Graph = G>,
    T::Context: Clone,
    G::NodeId: Send,
    G::EdgeId: Send,
    E: From<<G as graph_query::AsyncAdjacentEdgeSearch<Q>>::Error>
        + From<<G as graph_core::AsyncEdgeEndpoints>::Error>,
{
    use graph_query::AsyncTraversalExt;
    let edges = query.async_edges_with_error(graph_query::EdgeDirection::Both, condition, E::from);
    let nodes = graph_query::async_target_with_error(edges, E::from);
    require_send(nodes.collect_async()).await?;
    Ok(())
}

// 泛型保证：满足同步移动入口的链级错误约束后，返回值可直接继续推进。
#[allow(dead_code)]
fn generic_movement<'g, G, T, E>(query: T) -> Result<(), graph_query::TraversalError<E>>
where
    G: graph_core::OutEdges + graph_core::InEdges + graph_core::EdgeEndpoints + ?Sized + 'g,
    T: graph_query::Traversal<
            Position = graph_query::NodePosition<G::NodeId>,
            Error = graph_query::TraversalError<E>,
        > + graph_query::TraversalView<'g, Graph = G>,
    T::Context: Clone,
{
    use graph_query::TraversalExt;
    let query = query.out_edges().target().in_edges().source();
    graph_query::collect(query)?;
    Ok(())
}

// Project 输出只在访问对象存活期间使用，不逃逸为查询结果中的悬垂借用。
#[allow(dead_code)]
fn projected_search<M, P, Q>(
    graph: &SparseGraph<M, ()>,
    query: &Q,
) -> Result<(), graph_query::TraversalError<Infallible>>
where
    M: graph_core::Project<P>,
    Q: Fn(&M) -> bool + ?Sized,
{
    let query = graph_query::nodes_by_query(graph, query);
    let query = graph_query::try_filter_map(query, |view, item| {
        let keep = match graph_core::NodeAccess::node(view, item.position.id) {
            Some(node) => graph_core::Project::<P>::project(node.weight()).is_some(),
            None => false,
        };
        Ok::<_, Infallible>(if keep { Some(item) } else { None })
    });
    graph_query::collect(query)?;
    Ok(())
}

#[allow(dead_code)]
async fn async_projected_search<M, P, Q>(
    graph: &SparseGraph<M, ()>,
    query: &Q,
) -> Result<(), graph_query::TraversalError<Infallible>>
where
    M: graph_core::Project<P> + Sync,
    Q: Fn(&M) -> bool + Sync + ?Sized,
{
    let view = SparseAsyncRead::new(graph);
    let query = graph_query::async_nodes_by_query(&view, query);
    let query = graph_query::await_filter_map(query, |view, item| async move {
        let keep = match view.node(item.position.id).await? {
            Some(node) => graph_core::Project::<P>::project(node.weight()).is_some(),
            None => false,
        };
        Ok::<_, Infallible>(if keep { Some(item) } else { None })
    });
    require_send(graph_query::collect_async(query)).await?;
    Ok(())
}

#[allow(dead_code)]
fn recursive_path(
    graph: &SparseGraph<(), ()>,
    ids: Vec<SparseNodeId>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::*;
    let query = expand(
        nodes_by_id(graph, ids.into_iter()),
        3,
        |view, item| target(out_edges(seed::<_, _, _, Infallible>(view, item))),
        |_, _, depth| ExpandControl::Continue {
            emit: true,
            descend: depth < 2,
        },
    );
    collect(take(query, 5))?;
    Ok(())
}

#[allow(dead_code)]
async fn async_recursive_callback_path<'a>(
    graph: &SparseGraph<Model<'a>, ()>,
    ids: Vec<SparseNodeId>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::*;
    let view = SparseAsyncRead::new(graph);
    let query = async_expand(
        async_nodes_by_id(&view, ids.into_iter()),
        3,
        |view, item| {
            async_target(async_out_edges(async_seed::<_, _, _, Infallible>(
                view, item,
            )))
        },
        |_, _, depth| {
            if depth == 2 {
                ExpandControl::Stop { emit: true }
            } else {
                ExpandControl::Continue {
                    emit: true,
                    descend: true,
                }
            }
        },
    );
    let query = await_filter_map(query, |view, item| async move {
        let keep = match view.node(item.position.id).await? {
            Some(node) => !node.weight().name.is_empty(),
            None => false,
        };
        Ok::<_, Infallible>(if keep { Some(item) } else { None })
    });
    require_send(collect_async(async_take(query, 5))).await?;
    Ok(())
}

// 链级错误与 Sparse 后端的 Infallible 不同，逐步映射而不嵌套错误类型。
#[allow(dead_code)]
async fn mapped_movement_path(
    graph: &SparseGraph<(), ()>,
    ids: Vec<SparseNodeId>,
) -> Result<(), graph_query::TraversalError<&'static str>> {
    use graph_query::*;
    let view = SparseAsyncRead::new(graph);
    let query = async_map_execution_error(
        async_nodes_by_id(&view, ids.into_iter()),
        |error: Infallible| -> &'static str { match error {} },
    );
    let query = async_out_edges_with_error(query, |error: Infallible| -> &'static str {
        match error {}
    });
    let query = async_target_with_error(query, |error: Infallible| -> &'static str {
        match error {}
    });
    require_send(collect_async(query)).await?;
    Ok(())
}

#[allow(dead_code)]
fn fluent_sync(
    graph: &SparseGraph<(), ()>,
    ids: Vec<SparseNodeId>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::{AsyncTraversalExt, TraversalExt};
    graph_query::nodes_by_id(graph, ids.into_iter())
        .map_context(|position, ()| position.id)
        .out_edges()
        .target()
        .filter_results(|_, _| true)
        .take(4)
        .boxed()
        .collect()?;
    // Seed 同时实现两套推进协议，两种扩展 trait 同时导入也能明确选择。
    let item = graph_query::Traverser {
        position: graph_query::NodePosition {
            id: graph_core::NodeIds::node_ids(graph).next().unwrap(),
        },
        context: (),
    };
    let _sync = graph_query::seed::<_, _, _, Infallible>(graph, item.clone()).take(1);
    let _async = graph_query::async_seed::<_, _, _, Infallible>(graph, item).async_take(1);
    Ok(())
}

#[allow(dead_code)]
async fn fluent_async(
    graph: &SparseGraph<(), ()>,
    ids: Vec<SparseNodeId>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::AsyncTraversalExt;
    let view = SparseAsyncRead::new(graph);
    let result = graph_query::async_nodes_by_id(&view, ids.into_iter())
        .async_map_context(|position, ()| position.id)
        .async_out_edges()
        .async_target()
        .async_filter_results(|_, _| true)
        .async_take(4)
        .boxed_async()
        .collect_async();
    require_send(result).await?;
    let _count = graph_query::async_nodes_by_id(&view, std::iter::empty())
        .count_async()
        .await;
    Ok(())
}

// 计数终结可直接消费具体查询，保留完整查询错误分类且异步 Future 为 Send。
#[allow(dead_code)]
fn count_path(
    graph: &SparseGraph<(), ()>,
    ids: Vec<SparseNodeId>,
) -> Result<usize, graph_query::CountError<graph_query::TraversalError<Infallible>>> {
    graph_query::count(graph_query::nodes_by_id(graph, ids.into_iter()))
}

#[allow(dead_code)]
async fn async_count_path(
    graph: &SparseGraph<(), ()>,
    ids: Vec<SparseNodeId>,
) -> Result<usize, graph_query::CountError<graph_query::TraversalError<Infallible>>> {
    let view = SparseAsyncRead::new(graph);
    require_send(graph_query::count_async(graph_query::async_nodes_by_id(
        &view,
        ids.into_iter(),
    )))
    .await
}

// 原起点和外部借用跨越分叉、存在性子查询及装箱，避免隐式 static 约束。
#[allow(dead_code)]
fn context_branch_boxed(
    graph: &SparseGraph<(), ()>,
    ids: Vec<SparseNodeId>,
    label: &str,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::*;
    let query = map_context(nodes_by_id(graph, ids.into_iter()), |position, ()| {
        (position.id, label)
    });
    let query = where_exists(query, |view, item| {
        out_edges(seed::<_, _, _, Infallible>(view, item))
    });
    let query = flat_map(query, |view, item| {
        target(out_edges(seed::<_, _, _, Infallible>(view, item)))
    });
    let query = boxed(query);
    let _results = collect(query)?;
    Ok(())
}

#[allow(dead_code)]
async fn async_context_branch_boxed(
    graph: &SparseGraph<(), ()>,
    ids: Vec<SparseNodeId>,
    label: &str,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    use graph_query::*;
    let view = SparseAsyncRead::new(graph);
    let query = async_map_context(async_nodes_by_id(&view, ids.into_iter()), |position, ()| {
        (position.id, label)
    });
    let query = async_where_exists(query, |view, item| {
        async_out_edges(async_seed::<_, _, _, Infallible>(view, item))
    });
    let query = async_flat_map(query, |view, item| {
        async_target(async_out_edges(async_seed::<_, _, _, Infallible>(
            view, item,
        )))
    });
    let query = boxed_async(query);
    let _results = require_send(collect_async(query)).await?;
    Ok(())
}

// 完整收集消费读取查询后，回调可以取得同图的独占借用。
#[allow(dead_code)]
fn select_then_write(
    graph: &mut SparseGraph<(), ()>,
    ids: Vec<SparseNodeId>,
) -> Result<
    graph_query::WriteReport<
        graph_query::Traverser<graph_query::NodePosition<SparseNodeId>>,
        &'static str,
    >,
    graph_query::TraversalError<Infallible>,
> {
    graph_query::select_and_write(
        graph,
        |view| graph_query::collect(graph_query::query(view).nodes_by_id(ids)),
        |graph, target| match graph_core::GraphRemove::remove_node(graph, target.position.id) {
            Ok(true) => Ok(()),
            Ok(false) => Err("目标失效"),
            Err(_) => Err("删除失败"),
        },
    )
}

// 不可 Clone 的目标可由异步回调拥有；失败归还目标，Future 可借外部会话。
struct WriteTarget {
    id: SparseNodeId,
    payload: String,
}
#[allow(dead_code)]
async fn owned_async_write(
    targets: Vec<WriteTarget>,
    session: &std::sync::atomic::AtomicUsize,
) -> Option<graph_query::WriteReport<WriteTarget, &'static str>> {
    let mut batch = graph_query::async_write_batch(targets, |target| async move {
        session.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let _id = target.id;
        if target.payload.is_empty() {
            Err(graph_query::WriteFailure {
                target,
                error: "无效内容",
            })
        } else {
            Ok(())
        }
    });
    require_send(batch.run()).await
}

// Walker 的剩余节点流可继续移动；保留原算法的节点去重与顺序。
#[allow(dead_code)]
async fn walker_query_path(
    graph: &SparseGraph<(), ()>,
    start: SparseNodeId,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    let view = SparseAsyncRead::new(graph);
    let query = graph_query::async_walk(graph_query::AsyncBfs::new(&view, start));
    graph_query::collect_async(graph_query::async_target(graph_query::async_out_edges(
        query,
    )))
    .await?;
    let query = graph_query::async_walk(graph_query::AsyncDfs::new(&view, start));
    graph_query::collect_async(query).await?;
    Ok(())
}

#[allow(dead_code)]
fn sync_walker_query_path(
    graph: &SparseGraph<(), ()>,
    start: SparseNodeId,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    let query = graph_query::walk(graph, graph_query::Bfs::new(graph, start));
    graph_query::collect(graph_query::target(graph_query::out_edges(query)))?;
    graph_query::collect(graph_query::walk(
        graph,
        graph_query::Dfs::new(graph, start),
    ))?;
    Ok(())
}

// 只编译、不运行：借用谓词捕获非 static 字符串，模型不要求 Clone。
#[allow(dead_code)]
async fn traversal_search_path<'a>(
    graph: &SparseGraph<Model<'a>, Model<'a>>,
    wanted: &str,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    let view = SparseAsyncRead::new(graph);
    let predicate = |model: &Model<'a>| model.name == wanted;
    let nodes = graph_query::async_nodes_by_query(&view, &predicate);
    let edges = graph_query::async_out_edges(nodes);
    let result = graph_query::collect_async(graph_query::async_target(edges));
    require_send(result).await?;
    let edges = graph_query::async_edges_by_query(&view, &predicate);
    graph_query::collect_async(graph_query::async_source(edges)).await?;
    Ok(())
}

#[allow(dead_code)]
async fn traversal_ids_path<'a>(
    graph: &SparseGraph<Model<'a>, ()>,
    ids: Vec<SparseNodeId>,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    let view = SparseAsyncRead::new(graph);
    let nodes = graph_query::async_nodes_by_id(&view, ids.into_iter());
    graph_query::collect_async(graph_query::async_source(graph_query::async_in_edges(
        nodes,
    )))
    .await?;
    Ok(())
}

#[allow(dead_code)]
fn sync_traversal_path<'a>(
    graph: &SparseGraph<Model<'a>, ()>,
    ids: Vec<SparseNodeId>,
    wanted: &str,
) -> Result<(), graph_query::TraversalError<Infallible>> {
    let predicate = |model: &Model<'a>| model.name == wanted;
    graph_query::collect(graph_query::target(graph_query::out_edges(
        graph_query::nodes_by_query(graph, &predicate),
    )))?;
    graph_query::collect(graph_query::source(graph_query::in_edges(
        graph_query::nodes_by_id(graph, ids.into_iter()),
    )))?;
    Ok(())
}

fn require_send<T: Send>(value: T) -> T {
    value
}

// 不派生 Clone，并携带非 static 借用，避免接口意外强加模型复制和静态约束。
struct Model<'a> {
    name: &'a str,
}

#[allow(dead_code)]
async fn read_path<'a>(
    graph: &SparseGraph<Model<'a>, ()>,
    start: SparseNodeId,
) -> Result<(), Infallible> {
    let view = SparseAsyncRead::new(graph);
    let mut bfs = AsyncBfs::new(&view, start);
    while let Some(id) = bfs.next().await? {
        let _cursor = view.out_neighbors(id).await?;
        if let Some(node) = view.node(id).await? {
            let _name = node.weight().name;
        }
    }
    Ok(())
}
