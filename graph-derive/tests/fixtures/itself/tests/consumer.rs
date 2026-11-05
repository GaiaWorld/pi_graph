#[derive(graph_derive::EdgeExt)]
#[graph(core = graph_core)]
enum Edge { Weight(u8) }
#[test]
fn same_package_integration_uses_explicit_runtime_library() {
    let x = Edge::Weight(9);
    assert_eq!(*graph_core::Project::<EdgeWeight>::project(&x).unwrap().field_0(), 9);
}
