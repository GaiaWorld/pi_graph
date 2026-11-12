use graph_core::{NodePorts, NodeRef, PortRef};
use graph_storage::NodePortsView;

fn escape<R>(view: NodePortsView<R>) -> &'static <R::Weight as NodePorts>::ValueType
where
    R: NodeRef,
    R::Weight: NodePorts<PortId = u32>,
{
    let port = view.input_port(1).unwrap();
    port.value_type()
}
fn main() {}
