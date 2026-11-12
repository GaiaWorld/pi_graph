//! 编译消费者：验证同一视图上的 BFS 身份可交给异步节点访问。
//! 不运行尚未实现的遍历入口，不作为行为验收。
use graph_core::{AsyncNodeAccess, AsyncOutNeighbors, NodeRef};
use graph_query::{AsyncBfs, AsyncWalker};

#[allow(dead_code)]
async fn consume<G>(view: &G, start: G::NodeId) -> Result<(), <G as AsyncOutNeighbors>::Error>
where
    G: AsyncOutNeighbors + AsyncNodeAccess<Error = <G as AsyncOutNeighbors>::Error>,
    G::NodeId: Send,
{
    let mut bfs = AsyncBfs::new(view, start);
    while let Some(id) = bfs.next().await? {
        if let Some(node) = AsyncNodeAccess::node(view, id).await? {
            let _data = node.weight();
        }
    }
    Ok(())
}
