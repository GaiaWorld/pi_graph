use graph_core::{Project, ProjectMut};
use graph_derive::{EdgeExt, NodeExt};

#[derive(NodeExt)]
enum Tile {
    Ground { height: i32, name: String },
    Water(u8),
    Empty,
}
#[derive(EdgeExt)]
enum Link {
    Road(i32),
    Empty,
}

#[test]
fn model_views_and_projections() {
    let mut tile = Tile::Ground {
        height: 3,
        name: "hill".into(),
    };
    assert_eq!(tile.label(), TileLabel::Ground);
    assert!(Tile::is_ground(&tile));
    assert!(!tile.is_water());
    assert!(tile.as_water().is_none());
    let view = Project::<TileGround>::project(&tile).unwrap();
    assert_eq!(*view.height(), 3);
    assert_eq!(view.name(), "hill");
    let mut view = ProjectMut::<TileGround>::project_mut(&mut tile).unwrap();
    *view.height_mut() = 9;
    view.name_mut().push('!');
    assert_eq!(*view.height(), 9);
    assert_eq!(tile.as_ground().unwrap().name(), "hill!");
    let mut water = Tile::Water(2);
    *water.as_water_mut().unwrap().field_0_mut() = 4;
    assert_eq!(*water.as_water().unwrap().field_0(), 4);
    assert!(Tile::Empty.as_empty().is_some());
    assert!(ProjectMut::<TileEmpty>::project_mut(&mut Tile::Empty).is_some());
    let mut link = Link::Road(5);
    *ProjectMut::<LinkRoad>::project_mut(&mut link)
        .unwrap()
        .field_0_mut() = 8;
    assert_eq!(*Project::<LinkRoad>::project(&link).unwrap().field_0(), 8);
    assert!(Link::Empty.is_empty());
}
