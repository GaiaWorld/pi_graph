//! 具体公共消费者：只验证借用模型与同步读取组合，不运行实现桩。
use graph_core::{AsyncNodeAccess, AsyncOutNeighbors, NodeRef};
use graph_query::{AsyncBfs, AsyncWalker};
use graph_storage::{SparseAsyncRead, SparseGraph, SparseNodeId};
use std::convert::Infallible;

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
