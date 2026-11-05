
#[derive(graph_derive::NodeExt)]

enum Model { Value(u8) }
fn main() {
    let mut x = Model::Value(4);
    *renamed_runtime::ProjectMut::<ModelValue>::project_mut(&mut x).unwrap().field_0_mut() = 7;
    assert_eq!(*renamed_runtime::Project::<ModelValue>::project(&x).unwrap().field_0(), 7);
}
