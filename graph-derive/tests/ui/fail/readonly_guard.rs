#[derive(graph_derive::NodeExt)] enum Model { A(u8) } fn reject(x: &std::cell::RefCell<Model>) { let mut guard = graph_core::NodeReference::new(0, x.borrow()); let _ = graph_core::ProjectMut::<ModelA>::project_mut(&mut guard); }
fn main() {}
