
#[derive(graph_derive::NodeExt)]

enum Model { Value(u8) }
fn main() {
    let mut x = Model::Value(4);
    *graph_core::ProjectMut::<ModelValue>::project_mut(&mut x).unwrap().field_0_mut() = 7;
    assert_eq!(*graph_core::Project::<ModelValue>::project(&x).unwrap().field_0(), 7);
}
