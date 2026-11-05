#[derive(graph_derive::NodeExt)] enum Model { A(u8) } fn reject(x: &std::cell::RefCell<Model>) -> ModelARef<'_> { let guard = graph_core::NodeReference::new(0, x.borrow()); graph_core::Project::<ModelA>::project(&guard).unwrap() }
fn main() {}
