//! 规则网格配对芯：分块布局、构造预检及无分配访问与扫描。
use super::*;

#[cfg(test)]
#[test]
fn large_square_coordinates_do_not_overflow_parity() {
    let extent = GridExtent {
        width: i32::MAX as usize,
        height: 3,
    };
    // No allocation: exercise the coordinate primitive at the contract's upper limit.
    let c = GridCoord {
        a: i32::MAX - 1,
        b: 2,
    };
    assert!(border_location::<Square4>(&extent, c, SquareDir4::Right).is_some());
    assert!(border_location::<Square4>(&extent, c, SquareDir4::Down).is_some());
    assert!(border_location::<Square4>(&extent, c, SquareDir4::Left).is_some());
    assert!(border_location::<Square4>(&extent, c, SquareDir4::Up).is_some());
}

#[cfg(test)]
#[test]
fn scan_acceptance_t33() {
    let g =
        GridGraph::<(), i32, Square4, Bidirectional>::from_fn(2, 1, |_| (), |_| [10, 20]).unwrap();
    let q = |n: &i32| *n == 20;
    let mut it = GridMatches {
        ids: g.links(),
        query: &q,
    };
    assert_eq!(
        it.next(),
        Some(GridLink {
            source: GridCoord { a: 1, b: 0 },
            direction: SquareDir4::Left
        })
    );
    assert_eq!(it.next(), None);
}

#[cfg(test)]
#[test]
fn scan_acceptance_t29() {
    let g = GridGraph::<(), i32, Square8>::new(2, 2).unwrap();
    let q = |n: Option<&i32>| n.is_none();
    let mut it = GridMatches {
        ids: g.links(),
        query: &q,
    };
    assert_eq!(it.by_ref().count(), 4);
    assert_eq!(it.next(), None);
}

#[cfg(test)]
#[test]
fn scan_acceptance_t40() {
    let g =
        GridGraph::<(), i32, Hex6>::from_fn(1, 1, |_| (), |id| if id.is_some() { 42 } else { -1 })
            .unwrap();
    let q = |n: &i32| *n == 42;
    let mut it = GridMatches {
        ids: g.borders(),
        query: &q,
    };
    assert_eq!(it.by_ref().count(), 6);
    assert_eq!(it.next(), None);
}

#[cfg(test)]
#[test]
fn scan_acceptance_t39() {
    let g =
        GridGraph::<i32, (), Square4>::from_fn(3, 1, |c| c.map_or(-1, |c| c.a), |_| ()).unwrap();
    let q = |n: &i32| *n >= 1;
    let mut it = GridMatches {
        ids: g.tiles(),
        query: &q,
    };
    assert_eq!(
        it.by_ref().collect::<Vec<_>>(),
        vec![GridCoord { a: 1, b: 0 }, GridCoord { a: 2, b: 0 }]
    );
    assert_eq!(it.next(), None);
}

fn make_iter<N, E, T: GridTopology, M: EdgeMode, I>(
    graph: &GridGraph<N, E, T, M>,
    kind: GridIteration,
) -> GridIter<'_, N, E, T, M, I> {
    GridIter {
        graph,
        kind,
        cursor: 0,
        direction: 0,
        item: PhantomData,
    }
}

#[cfg(test)]
#[test]
fn iterator_acceptance_t38() {
    let g = GridGraph::<(), (), Square4>::new(2, 1).unwrap();
    let a = GridCoord { a: 0, b: 0 };
    let b = GridCoord { a: 1, b: 0 };
    let mut it = GridIter {
        graph: &g,
        kind: GridIteration::Links,
        cursor: 0,
        direction: 0,
        item: PhantomData::<GridLink<SquareDir4>>,
    };
    assert_eq!(
        it.by_ref().collect::<Vec<_>>(),
        vec![
            GridLink {
                source: a,
                direction: SquareDir4::Right
            },
            GridLink {
                source: b,
                direction: SquareDir4::Left
            }
        ]
    );
    assert_eq!(it.next(), None);
    let mut incoming = GridIter {
        graph: &g,
        kind: GridIteration::Adjacent {
            coord: a,
            incoming: true,
        },
        cursor: 0,
        direction: 0,
        item: PhantomData::<GridLink<SquareDir4>>,
    };
    assert_eq!(
        incoming.next(),
        Some(GridLink {
            source: b,
            direction: SquareDir4::Left
        })
    );
    assert_eq!(incoming.next(), None);
}

#[cfg(test)]
#[test]
fn iterator_acceptance_t37() {
    let mut ids = Vec::new();
    let g = GridGraph::<(), (), Hex6>::from_fn(
        3,
        2,
        |_| (),
        |id| {
            if let Some(id) = id {
                ids.push(id);
            }
            ()
        },
    )
    .unwrap();
    let mut it = GridIter {
        graph: &g,
        kind: GridIteration::Borders,
        cursor: 0,
        direction: 0,
        item: PhantomData::<BorderId>,
    };
    assert_eq!(it.by_ref().collect::<Vec<_>>(), ids);
    assert_eq!(it.next(), None);
}

#[cfg(test)]
#[test]
fn iterator_acceptance_t36() {
    let g = GridGraph::<(), (), Square4>::new(3, 2).unwrap();
    let mut it = GridIter {
        graph: &g,
        kind: GridIteration::Tiles,
        cursor: 0,
        direction: 0,
        item: PhantomData::<GridCoord>,
    };
    assert_eq!(
        it.by_ref().collect::<Vec<_>>(),
        vec![
            GridCoord { a: 0, b: 0 },
            GridCoord { a: 1, b: 0 },
            GridCoord { a: 0, b: 1 },
            GridCoord { a: 1, b: 1 },
            GridCoord { a: 2, b: 0 },
            GridCoord { a: 2, b: 1 }
        ]
    );
    assert_eq!(it.next(), None);
    let mut adjacent = GridIter {
        graph: &g,
        kind: GridIteration::Adjacent {
            coord: GridCoord { a: 0, b: 0 },
            incoming: false,
        },
        cursor: 0,
        direction: 0,
        item: PhantomData::<GridCoord>,
    };
    assert_eq!(
        adjacent.by_ref().collect::<Vec<_>>(),
        vec![GridCoord { a: 1, b: 0 }, GridCoord { a: 0, b: 1 }]
    );
}

fn border_side<N, E, T: GridTopology, M: EdgeMode>(
    graph: &GridGraph<N, E, T, M>,
    id: BorderId,
) -> Option<(GridCoord, T::Direction)> {
    if (id.first.a, id.first.b) >= (id.second.a, id.second.b) {
        return None;
    }
    let (coord, other) = if contains(&graph.extent, id.first) {
        (id.first, id.second)
    } else if contains(&graph.extent, id.second) {
        (id.second, id.first)
    } else {
        return None;
    };
    let offset = (other.a.checked_sub(coord.a)?, other.b.checked_sub(coord.b)?);
    T::directions()
        .iter()
        .copied()
        .find(|&d| T::has_border(d) && T::offset(d) == offset)
        .map(|d| (coord, d))
}

// Inverse of border_slot: a valid tile and physical direction select one unique block slot.
fn border_location<T: GridTopology>(
    extent: &GridExtent,
    coord: GridCoord,
    direction: T::Direction,
) -> Option<(usize, usize)> {
    if !contains(extent, coord) || !T::has_border(direction) {
        return None;
    }
    let (da, db) = T::offset(direction);
    let a = coord.a;
    let b = coord.b;
    if T::HEXAGONAL {
        let (u, v, slot) = match (da, db) {
            (1, 0) => (a, b, 0),
            (-1, 0) => (a - 1, b, 0),
            (0, 1) => (a, b, 1),
            (0, -1) => (a, b - 1, 1),
            (1, -1) => (a, b - 1, 2),
            (-1, 1) => (a - 1, b, 2),
            _ => return None,
        };
        Some((
            ((v + 1) as usize) * (extent.width + 1) + (u + 1) as usize,
            slot,
        ))
    } else {
        // Select the even-parity endpoint of the geometric segment.
        let (u, v, slot) = match (da, db) {
            (1, 0) => {
                let u = a + 1;
                if (u & 1) == (b & 1) {
                    (u, b, 2)
                } else {
                    (u, b + 1, 0)
                }
            }
            (-1, 0) => {
                if (a & 1) == (b & 1) {
                    (a, b, 2)
                } else {
                    (a, b + 1, 0)
                }
            }
            (0, 1) => {
                let v = b + 1;
                if (a & 1) == (v & 1) {
                    (a, v, 1)
                } else {
                    (a + 1, v, 3)
                }
            }
            (0, -1) => {
                if (a & 1) == (b & 1) {
                    (a, b, 1)
                } else {
                    (a + 1, b, 3)
                }
            }
            _ => return None,
        };
        let u = u as usize;
        let v = v as usize;
        let block = (v / 2) * (extent.width + 1)
            + if v % 2 == 0 {
                u / 2
            } else {
                extent.width / 2 + 1 + u / 2
            };
        Some((block, slot))
    }
}

fn contains(extent: &GridExtent, coord: GridCoord) -> bool {
    coord.a >= 0
        && coord.b >= 0
        && (coord.a as usize) < extent.width
        && (coord.b as usize) < extent.height
}

fn physical_coord(columns: usize, index: usize) -> GridCoord {
    let block = index / 4;
    GridCoord {
        a: ((block % columns) * 2 + index % 2) as i32,
        b: ((block / columns) * 2 + (index % 4) / 2) as i32,
    }
}

fn canonical(first: GridCoord, second: GridCoord) -> BorderId {
    if (first.a, first.b) < (second.a, second.b) {
        BorderId { first, second }
    } else {
        BorderId {
            first: second,
            second: first,
        }
    }
}

fn check_bytes<V>(count: usize) -> Result<(), GridBuildError> {
    let bytes = count
        .checked_mul(std::mem::size_of::<V>())
        .ok_or(GridBuildError::CapacityOverflow)?;
    if bytes > isize::MAX as usize {
        return Err(GridBuildError::CapacityOverflow);
    }
    Ok(())
}

// Returns effective tile, physical-border and directed-link counts; shared by preflight and readers.
fn checked_counts<T: GridTopology>(
    w: usize,
    h: usize,
) -> Result<(usize, usize, usize), GridBuildError> {
    let overflow = || GridBuildError::CapacityOverflow;
    let tiles = w.checked_mul(h).ok_or_else(overflow)?;
    let straight = (w - 1)
        .checked_mul(h)
        .and_then(|a| w.checked_mul(h - 1).and_then(|b| a.checked_add(b)))
        .ok_or_else(overflow)?;
    let diagonal = (w - 1).checked_mul(h - 1).ok_or_else(overflow)?;
    let boundary = if T::HEXAGONAL {
        w.checked_mul(4)
            .and_then(|a| h.checked_mul(4).and_then(|b| a.checked_add(b)))
            .and_then(|n| n.checked_sub(2))
            .ok_or_else(overflow)?
    } else {
        w.checked_add(h)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(overflow)?
    };
    let interior = if T::HEXAGONAL {
        straight.checked_add(diagonal).ok_or_else(overflow)?
    } else {
        straight
    };
    let borders = interior.checked_add(boundary).ok_or_else(overflow)?;
    let links = straight
        .checked_mul(2)
        .and_then(|n| {
            diagonal
                .checked_mul(if T::HEXAGONAL {
                    2
                } else if T::directions().len() == 8 {
                    4
                } else {
                    0
                })
                .and_then(|d| n.checked_add(d))
        })
        .ok_or_else(overflow)?;
    Ok((tiles, borders, links))
}

// Decode a physical edge slot, retaining real outer borders but rejecting fully redundant slots.
fn border_slot<T: GridTopology>(
    extent: &GridExtent,
    block: usize,
    slot: usize,
) -> Option<BorderId> {
    let (first, second) = if T::HEXAGONAL {
        let u = (block % (extent.width + 1)) as i32 - 1;
        let v = (block / (extent.width + 1)) as i32 - 1;
        let a = GridCoord { a: u, b: v };
        let b = GridCoord { a: u + 1, b: v };
        let c = GridCoord { a: u, b: v + 1 };
        match slot {
            0 => (a, b),
            1 => (a, c),
            2 => (b, c),
            _ => return None,
        }
    } else {
        let pair = block / (extent.width + 1);
        let rem = block % (extent.width + 1);
        let even_row = extent.width / 2 + 1;
        let (u, v) = if rem < even_row {
            (rem * 2, pair * 2)
        } else {
            ((rem - even_row) * 2 + 1, pair * 2 + 1)
        };
        let u = u as i32;
        let v = v as i32;
        match slot {
            0 => (
                GridCoord { a: u - 1, b: v - 1 },
                GridCoord { a: u, b: v - 1 },
            ),
            1 => (GridCoord { a: u, b: v - 1 }, GridCoord { a: u, b: v }),
            2 => (GridCoord { a: u - 1, b: v }, GridCoord { a: u, b: v }),
            3 => (
                GridCoord { a: u - 1, b: v - 1 },
                GridCoord { a: u - 1, b: v },
            ),
            _ => return None,
        }
    };
    (contains(extent, first) || contains(extent, second)).then(|| canonical(first, second))
}

pub(super) fn square4_directions() -> &'static [SquareDir4] {
    &[
        SquareDir4::Up,
        SquareDir4::Right,
        SquareDir4::Down,
        SquareDir4::Left,
    ]
}

pub(super) fn square4_offset(_direction: SquareDir4) -> (i32, i32) {
    match _direction {
        SquareDir4::Up => (0, -1),
        SquareDir4::Right => (1, 0),
        SquareDir4::Down => (0, 1),
        SquareDir4::Left => (-1, 0),
    }
}

pub(super) fn square4_opposite(_direction: SquareDir4) -> SquareDir4 {
    match _direction {
        SquareDir4::Up => SquareDir4::Down,
        SquareDir4::Right => SquareDir4::Left,
        SquareDir4::Down => SquareDir4::Up,
        SquareDir4::Left => SquareDir4::Right,
    }
}

pub(super) fn square4_has_border(_direction: SquareDir4) -> bool {
    true
}

pub(super) fn square4_block_from_fn<V, F: FnMut(usize) -> V>(_init: F) -> [V; 4] {
    std::array::from_fn(_init)
}

pub(super) fn square4_block_get<V>(_block: &[V; 4], _slot: usize) -> Option<&V> {
    _block.get(_slot)
}

pub(super) fn square4_block_get_mut<V>(_block: &mut [V; 4], _slot: usize) -> Option<&mut V> {
    _block.get_mut(_slot)
}

pub(super) fn square8_directions() -> &'static [SquareDir8] {
    &[
        SquareDir8::Up,
        SquareDir8::UpRight,
        SquareDir8::Right,
        SquareDir8::DownRight,
        SquareDir8::Down,
        SquareDir8::DownLeft,
        SquareDir8::Left,
        SquareDir8::UpLeft,
    ]
}

pub(super) fn square8_offset(_direction: SquareDir8) -> (i32, i32) {
    match _direction {
        SquareDir8::Up => (0, -1),
        SquareDir8::UpRight => (1, -1),
        SquareDir8::Right => (1, 0),
        SquareDir8::DownRight => (1, 1),
        SquareDir8::Down => (0, 1),
        SquareDir8::DownLeft => (-1, 1),
        SquareDir8::Left => (-1, 0),
        SquareDir8::UpLeft => (-1, -1),
    }
}

pub(super) fn square8_opposite(_direction: SquareDir8) -> SquareDir8 {
    match _direction {
        SquareDir8::Up => SquareDir8::Down,
        SquareDir8::UpRight => SquareDir8::DownLeft,
        SquareDir8::Right => SquareDir8::Left,
        SquareDir8::DownRight => SquareDir8::UpLeft,
        SquareDir8::Down => SquareDir8::Up,
        SquareDir8::DownLeft => SquareDir8::UpRight,
        SquareDir8::Left => SquareDir8::Right,
        SquareDir8::UpLeft => SquareDir8::DownRight,
    }
}

pub(super) fn square8_has_border(_direction: SquareDir8) -> bool {
    matches!(
        _direction,
        SquareDir8::Up | SquareDir8::Right | SquareDir8::Down | SquareDir8::Left
    )
}

pub(super) fn square8_block_from_fn<V, F: FnMut(usize) -> V>(_init: F) -> [V; 4] {
    std::array::from_fn(_init)
}

pub(super) fn square8_block_get<V>(_block: &[V; 4], _slot: usize) -> Option<&V> {
    _block.get(_slot)
}

pub(super) fn square8_block_get_mut<V>(_block: &mut [V; 4], _slot: usize) -> Option<&mut V> {
    _block.get_mut(_slot)
}

pub(super) fn hex6_directions() -> &'static [HexDir6] {
    &[
        HexDir6::QPositive,
        HexDir6::QPositiveRNegative,
        HexDir6::RNegative,
        HexDir6::QNegative,
        HexDir6::QNegativeRPositive,
        HexDir6::RPositive,
    ]
}

pub(super) fn hex6_offset(_direction: HexDir6) -> (i32, i32) {
    match _direction {
        HexDir6::QPositive => (1, 0),
        HexDir6::QPositiveRNegative => (1, -1),
        HexDir6::RNegative => (0, -1),
        HexDir6::QNegative => (-1, 0),
        HexDir6::QNegativeRPositive => (-1, 1),
        HexDir6::RPositive => (0, 1),
    }
}

pub(super) fn hex6_opposite(_direction: HexDir6) -> HexDir6 {
    match _direction {
        HexDir6::QPositive => HexDir6::QNegative,
        HexDir6::QPositiveRNegative => HexDir6::QNegativeRPositive,
        HexDir6::RNegative => HexDir6::RPositive,
        HexDir6::QNegative => HexDir6::QPositive,
        HexDir6::QNegativeRPositive => HexDir6::QPositiveRNegative,
        HexDir6::RPositive => HexDir6::RNegative,
    }
}

pub(super) fn hex6_has_border(_direction: HexDir6) -> bool {
    true
}

pub(super) fn hex6_block_from_fn<V, F: FnMut(usize) -> V>(_init: F) -> [V; 3] {
    std::array::from_fn(_init)
}

pub(super) fn hex6_block_get<V>(_block: &[V; 3], _slot: usize) -> Option<&V> {
    _block.get(_slot)
}

pub(super) fn hex6_block_get_mut<V>(_block: &mut [V; 3], _slot: usize) -> Option<&mut V> {
    _block.get_mut(_slot)
}

pub(super) fn shared_value<E>(_value: &E, _reverse: bool) -> &E {
    _value
}
pub(super) fn shared_value_mut<E>(_value: &mut E, _reverse: bool) -> &mut E {
    _value
}

pub(super) fn bidirectional_value<E>(_value: &[E; 2], _reverse: bool) -> &E {
    &_value[usize::from(_reverse)]
}
pub(super) fn bidirectional_value_mut<E>(_value: &mut [E; 2], _reverse: bool) -> &mut E {
    &mut _value[usize::from(_reverse)]
}
pub(super) fn edge_optional<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &GridGraph<N, E, T, M>,
    _id: GridLink<T::Direction>,
) -> Option<OptionalEdgeReference<GridCoord, GridLink<T::Direction>, &E>> {
    let (source, target) = endpoints(_graph, _id)?;
    Some(OptionalEdgeReference::new(
        _id,
        source,
        target,
        outgoing_border(_graph, source, _id.direction),
    ))
}
pub(super) fn edge_optional_mut<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &mut GridGraph<N, E, T, M>,
    _id: GridLink<T::Direction>,
) -> Option<OptionalEdgeReference<GridCoord, GridLink<T::Direction>, &mut E>> {
    let (source, target) = endpoints(_graph, _id)?;
    Some(OptionalEdgeReference::new(
        _id,
        source,
        target,
        outgoing_border_mut(_graph, source, _id.direction),
    ))
}
pub(super) fn search_optional_edges<'a, N, E, M: EdgeMode, Q: Fn(Option<&E>) -> bool + ?Sized>(
    _graph: &'a GridGraph<N, E, Square8, M>,
    _query: &'a Q,
) -> Result<GridMatches<'a, N, E, Square8, M, Q, GridLink<SquareDir8>>, std::convert::Infallible> {
    Ok(GridMatches {
        ids: links(_graph),
        query: _query,
    })
}
pub(super) fn optional_link_match_next<N, E, M: EdgeMode, Q: Fn(Option<&E>) -> bool + ?Sized>(
    _iter: &mut GridMatches<'_, N, E, Square8, M, Q, GridLink<SquareDir8>>,
) -> Option<GridLink<SquareDir8>> {
    let graph = _iter.ids.graph;
    let query = _iter.query;
    _iter.ids.find(|&id| {
        query(
            edge_optional(graph, id)
                .expect("valid link iterator")
                .weight(),
        )
    })
}
pub(super) fn edge<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &GridGraph<N, E, T, M>,
    _id: GridLink<T::Direction>,
) -> Option<EdgeReference<GridCoord, GridLink<T::Direction>, &E>> {
    let (source, target) = endpoints(_graph, _id)?;
    Some(EdgeReference::new(
        _id,
        source,
        target,
        outgoing_border(_graph, source, _id.direction)?,
    ))
}
pub(super) fn edge_mut<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &mut GridGraph<N, E, T, M>,
    _id: GridLink<T::Direction>,
) -> Option<EdgeReference<GridCoord, GridLink<T::Direction>, &mut E>> {
    let (source, target) = endpoints(_graph, _id)?;
    Some(EdgeReference::new(
        _id,
        source,
        target,
        outgoing_border_mut(_graph, source, _id.direction)?,
    ))
}
pub(super) fn search_edges<'a, N, E, T: GridTopology, M: EdgeMode, Q: Fn(&E) -> bool + ?Sized>(
    _graph: &'a GridGraph<N, E, T, M>,
    _query: &'a Q,
) -> Result<GridMatches<'a, N, E, T, M, Q, GridLink<T::Direction>>, std::convert::Infallible> {
    Ok(GridMatches {
        ids: links(_graph),
        query: _query,
    })
}
pub(super) fn link_match_next<N, E, T: GridTopology, M: EdgeMode, Q: Fn(&E) -> bool + ?Sized>(
    _iter: &mut GridMatches<'_, N, E, T, M, Q, GridLink<T::Direction>>,
) -> Option<GridLink<T::Direction>> {
    let graph = _iter.ids.graph;
    let query = _iter.query;
    _iter
        .ids
        .find(|&id| query(edge(graph, id).expect("physical link iterator").weight()))
}
pub(super) fn new<N, E, T: GridTopology, M: EdgeMode>(
    _width: usize,
    _height: usize,
) -> Result<GridGraph<N, E, T, M>, GridBuildError>
where
    N: Default,
    M::Value<E>: Default,
{
    from_fn(
        _width,
        _height,
        |_| N::default(),
        |_| M::Value::<E>::default(),
    )
}

pub(super) fn from_fn<N, E, T: GridTopology, M: EdgeMode, F, B>(
    _width: usize,
    _height: usize,
    _tile_init: F,
    _border_init: B,
) -> Result<GridGraph<N, E, T, M>, GridBuildError>
where
    F: FnMut(Option<GridCoord>) -> N,
    B: FnMut(Option<BorderId>) -> M::Value<E>,
{
    if _width == 0 || _height == 0 {
        return Err(GridBuildError::EmptyExtent);
    }
    if _width > i32::MAX as usize || _height > i32::MAX as usize {
        return Err(GridBuildError::CoordinateOverflow);
    }
    let overflow = || GridBuildError::CapacityOverflow;
    let columns = _width.checked_add(1).ok_or_else(overflow)? / 2;
    let rows = _height.checked_add(1).ok_or_else(overflow)? / 2;
    let tile_blocks_count = columns.checked_mul(rows).ok_or_else(overflow)?;
    tile_blocks_count.checked_mul(4).ok_or_else(overflow)?;
    let anchors = _width
        .checked_add(1)
        .and_then(|w| _height.checked_add(1).and_then(|h| w.checked_mul(h)))
        .ok_or_else(overflow)?;
    let edge_blocks_count = if T::HEXAGONAL {
        anchors
    } else {
        anchors.checked_add(1).ok_or_else(overflow)? / 2
    };
    edge_blocks_count
        .checked_mul(T::EDGE_SLOTS)
        .ok_or_else(overflow)?;
    checked_counts::<T>(_width, _height)?;
    check_bytes::<[N; 4]>(tile_blocks_count)?;
    check_bytes::<T::EdgeBlock<M::Value<E>>>(edge_blocks_count)?;
    let mut tile_blocks = Vec::new();
    let mut edge_blocks = Vec::new();
    tile_blocks
        .try_reserve_exact(tile_blocks_count)
        .map_err(GridBuildError::AllocationFailed)?;
    edge_blocks
        .try_reserve_exact(edge_blocks_count)
        .map_err(GridBuildError::AllocationFailed)?;
    let extent = GridExtent {
        width: _width,
        height: _height,
    };
    let mut tile_init = _tile_init;
    let mut border_init = _border_init;
    for block in 0..tile_blocks_count {
        tile_blocks.push(std::array::from_fn(|slot| {
            // Padding coordinates may equal i32::MAX, but never exceed it.
            let coord = physical_coord(columns, block * 4 + slot);
            tile_init(contains(&extent, coord).then_some(coord))
        }));
    }
    for block in 0..edge_blocks_count {
        edge_blocks.push(T::block_from_fn(|slot| {
            border_init(border_slot::<T>(&extent, block, slot))
        }));
    }
    Ok(GridGraph {
        extent,
        tile_blocks,
        edge_blocks,
        marker: PhantomData,
    })
}

pub(super) fn coord_next<N, E, T: GridTopology, M: EdgeMode>(
    _iter: &mut GridIter<'_, N, E, T, M, GridCoord>,
) -> Option<GridCoord> {
    match _iter.kind {
        GridIteration::Tiles => {
            while _iter.cursor < node_bound(_iter.graph) {
                let i = _iter.cursor;
                _iter.cursor += 1;
                if let Some(c) = node_at_index(_iter.graph, i) {
                    return Some(c);
                }
            }
            None
        }
        GridIteration::Adjacent { coord, .. } => {
            while let Some(&d) = T::directions().get(_iter.direction) {
                _iter.direction += 1;
                if let Some(c) = neighbor(_iter.graph, coord, d) {
                    return Some(c);
                }
            }
            None
        }
        _ => None,
    }
}
pub(super) fn border_next<N, E, T: GridTopology, M: EdgeMode>(
    _iter: &mut GridIter<'_, N, E, T, M, BorderId>,
) -> Option<BorderId> {
    if !matches!(_iter.kind, GridIteration::Borders) {
        return None;
    }
    while _iter.cursor < _iter.graph.edge_blocks.len() * T::EDGE_SLOTS {
        let i = _iter.cursor;
        _iter.cursor += 1;
        if let Some(id) =
            border_slot::<T>(&_iter.graph.extent, i / T::EDGE_SLOTS, i % T::EDGE_SLOTS)
        {
            return Some(id);
        }
    }
    None
}
pub(super) fn link_next<N, E, T: GridTopology, M: EdgeMode>(
    _iter: &mut GridIter<'_, N, E, T, M, GridLink<T::Direction>>,
) -> Option<GridLink<T::Direction>> {
    match _iter.kind {
        GridIteration::Links => {
            while _iter.cursor < node_bound(_iter.graph) {
                if let Some(source) = node_at_index(_iter.graph, _iter.cursor) {
                    while let Some(&direction) = T::directions().get(_iter.direction) {
                        _iter.direction += 1;
                        if neighbor(_iter.graph, source, direction).is_some() {
                            return Some(GridLink { source, direction });
                        }
                    }
                }
                _iter.cursor += 1;
                _iter.direction = 0;
            }
            None
        }
        GridIteration::Adjacent { coord, incoming } => {
            while let Some(&direction) = T::directions().get(_iter.direction) {
                _iter.direction += 1;
                if let Some(other) = neighbor(_iter.graph, coord, direction) {
                    return Some(if incoming {
                        GridLink {
                            source: other,
                            direction: T::opposite(direction),
                        }
                    } else {
                        GridLink {
                            source: coord,
                            direction,
                        }
                    });
                }
            }
            None
        }
        _ => None,
    }
}

pub(super) fn tile_match_next<
    'a,
    N,
    E,
    T: GridTopology,
    M: EdgeMode,
    Q: Fn(&N) -> bool + ?Sized,
>(
    _iter: &mut GridMatches<'a, N, E, T, M, Q, GridCoord>,
) -> Option<GridCoord> {
    let graph = _iter.ids.graph;
    let query = _iter.query;
    _iter
        .ids
        .find(|&id| query(tile(graph, id).expect("valid tile iterator")))
}

pub(super) fn border_match_next<
    'a,
    N,
    E,
    T: GridTopology,
    M: EdgeMode,
    Q: Fn(&M::Value<E>) -> bool + ?Sized,
>(
    _iter: &mut GridMatches<'a, N, E, T, M, Q, BorderId>,
) -> Option<BorderId> {
    let graph = _iter.ids.graph;
    let query = _iter.query;
    _iter
        .ids
        .find(|&id| query(border_by_id(graph, id).expect("valid border iterator")))
}

pub(super) fn width<N, E, T: GridTopology, M: EdgeMode>(_graph: &GridGraph<N, E, T, M>) -> usize {
    _graph.extent.width
}

pub(super) fn height<N, E, T: GridTopology, M: EdgeMode>(_graph: &GridGraph<N, E, T, M>) -> usize {
    _graph.extent.height
}

pub(super) fn tile_count<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &GridGraph<N, E, T, M>,
) -> usize {
    width(_graph) * height(_graph)
}

pub(super) fn border_count<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &GridGraph<N, E, T, M>,
) -> usize {
    checked_counts::<T>(width(_graph), height(_graph))
        .expect("validated extent")
        .1
}

pub(super) fn link_count<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &GridGraph<N, E, T, M>,
) -> usize {
    checked_counts::<T>(width(_graph), height(_graph))
        .expect("validated extent")
        .2
}

pub(super) fn node_bound<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &GridGraph<N, E, T, M>,
) -> usize {
    _graph.tile_blocks.len() * 4
}

pub(super) fn tiles<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &GridGraph<N, E, T, M>,
) -> GridIter<'_, N, E, T, M, GridCoord> {
    make_iter(_graph, GridIteration::Tiles)
}

pub(super) fn borders<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &GridGraph<N, E, T, M>,
) -> GridIter<'_, N, E, T, M, BorderId> {
    make_iter(_graph, GridIteration::Borders)
}

pub(super) fn links<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &GridGraph<N, E, T, M>,
) -> GridIter<'_, N, E, T, M, GridLink<T::Direction>> {
    make_iter(_graph, GridIteration::Links)
}

pub(super) fn node_ids<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &GridGraph<N, E, T, M>,
) -> GridIter<'_, N, E, T, M, GridCoord> {
    tiles(_graph)
}

pub(super) fn edge_ids<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &GridGraph<N, E, T, M>,
) -> GridIter<'_, N, E, T, M, GridLink<T::Direction>> {
    links(_graph)
}

pub(super) fn out_neighbors<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &GridGraph<N, E, T, M>,
    _node: GridCoord,
) -> GridIter<'_, N, E, T, M, GridCoord> {
    make_iter(
        _graph,
        GridIteration::Adjacent {
            coord: _node,
            incoming: false,
        },
    )
}

pub(super) fn in_neighbors<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &GridGraph<N, E, T, M>,
    _node: GridCoord,
) -> GridIter<'_, N, E, T, M, GridCoord> {
    make_iter(
        _graph,
        GridIteration::Adjacent {
            coord: _node,
            incoming: true,
        },
    )
}

pub(super) fn out_edges<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &GridGraph<N, E, T, M>,
    _node: GridCoord,
) -> GridIter<'_, N, E, T, M, GridLink<T::Direction>> {
    make_iter(
        _graph,
        GridIteration::Adjacent {
            coord: _node,
            incoming: false,
        },
    )
}

pub(super) fn in_edges<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &GridGraph<N, E, T, M>,
    _node: GridCoord,
) -> GridIter<'_, N, E, T, M, GridLink<T::Direction>> {
    make_iter(
        _graph,
        GridIteration::Adjacent {
            coord: _node,
            incoming: true,
        },
    )
}

pub(super) fn border_by_id<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &GridGraph<N, E, T, M>,
    _id: BorderId,
) -> Option<&M::Value<E>> {
    let (coord, direction) = border_side::<N, E, T, M>(_graph, _id)?;
    border(_graph, coord, direction)
}

pub(super) fn border_by_id_mut<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &mut GridGraph<N, E, T, M>,
    _id: BorderId,
) -> Option<&mut M::Value<E>> {
    let (coord, direction) = border_side::<N, E, T, M>(_graph, _id)?;
    border_mut(_graph, coord, direction)
}

pub(super) fn outgoing_border<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &GridGraph<N, E, T, M>,
    _coord: GridCoord,
    _direction: T::Direction,
) -> Option<&E> {
    let (da, db) = T::offset(_direction);
    let other = GridCoord {
        a: _coord.a.checked_add(da)?,
        b: _coord.b.checked_add(db)?,
    };
    let reverse = (_coord.a, _coord.b) > (other.a, other.b);
    Some(M::value(border(_graph, _coord, _direction)?, reverse))
}

pub(super) fn outgoing_border_mut<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &mut GridGraph<N, E, T, M>,
    _coord: GridCoord,
    _direction: T::Direction,
) -> Option<&mut E> {
    let (da, db) = T::offset(_direction);
    let other = GridCoord {
        a: _coord.a.checked_add(da)?,
        b: _coord.b.checked_add(db)?,
    };
    let reverse = (_coord.a, _coord.b) > (other.a, other.b);
    Some(M::value_mut(
        border_mut(_graph, _coord, _direction)?,
        reverse,
    ))
}

pub(super) fn node<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &GridGraph<N, E, T, M>,
    _id: GridCoord,
) -> Option<NodeReference<GridCoord, &N>> {
    Some(NodeReference::new(_id, tile(_graph, _id)?))
}

pub(super) fn node_mut<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &mut GridGraph<N, E, T, M>,
    _id: GridCoord,
) -> Option<NodeReference<GridCoord, &mut N>> {
    Some(NodeReference::new(_id, tile_mut(_graph, _id)?))
}

pub(super) fn endpoints<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &GridGraph<N, E, T, M>,
    _edge: GridLink<T::Direction>,
) -> Option<(GridCoord, GridCoord)> {
    Some((
        _edge.source,
        neighbor(_graph, _edge.source, _edge.direction)?,
    ))
}

pub(super) fn to_index<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &GridGraph<N, E, T, M>,
    _node: GridCoord,
) -> usize {
    assert!(contains(&_graph.extent, _node), "invalid grid coordinate");
    let a = _node.a as usize;
    let b = _node.b as usize;
    ((b / 2) * width(_graph).div_ceil(2) + a / 2) * 4 + (b % 2) * 2 + a % 2
}

pub(super) fn node_at_index<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &GridGraph<N, E, T, M>,
    _index: usize,
) -> Option<GridCoord> {
    if _index >= node_bound(_graph) {
        return None;
    }
    let coord = physical_coord(width(_graph).div_ceil(2), _index);
    contains(&_graph.extent, coord).then_some(coord)
}

pub(super) fn to_dense<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &GridGraph<N, E, T, M>,
    _id: GridCoord,
) -> Option<usize> {
    if !contains(&_graph.extent, _id) {
        return None;
    }
    let a = _id.a as usize;
    let b = _id.b as usize;
    let band_height = (height(_graph) - b / 2 * 2).min(2);
    let block_width = (width(_graph) - a / 2 * 2).min(2);
    Some((b / 2) * 2 * width(_graph) + (a / 2) * 2 * band_height + (b % 2) * block_width + a % 2)
}

pub(super) fn node_at_dense<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &GridGraph<N, E, T, M>,
    _index: usize,
) -> Option<GridCoord> {
    if _index >= tile_count(_graph) {
        return None;
    }
    let w = width(_graph);
    let band = _index / (w * 2);
    let band_height = (height(_graph) - band * 2).min(2);
    let within = _index % (w * 2);
    let column = within / (band_height * 2);
    let block_width = (w - column * 2).min(2);
    let slot = within % (band_height * 2);
    Some(GridCoord {
        a: (column * 2 + slot % block_width) as i32,
        b: (band * 2 + slot / block_width) as i32,
    })
}

pub(super) fn visit_map<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &GridGraph<N, E, T, M>,
) -> std::collections::HashSet<GridCoord> {
    std::collections::HashSet::new()
}

pub(super) fn version<N, E, T: GridTopology, M: EdgeMode>(_graph: &GridGraph<N, E, T, M>) -> () {
    ()
}

pub(super) fn snapshot<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &GridGraph<N, E, T, M>,
) -> Result<&GridGraph<N, E, T, M>, std::convert::Infallible> {
    Ok(_graph)
}

pub(super) fn search_tiles<'a, N, E, T: GridTopology, M: EdgeMode, Q: Fn(&N) -> bool + ?Sized>(
    _graph: &'a GridGraph<N, E, T, M>,
    _query: &'a Q,
) -> GridMatches<'a, N, E, T, M, Q, GridCoord> {
    GridMatches {
        ids: tiles(_graph),
        query: _query,
    }
}

pub(super) fn search_borders<
    'a,
    N,
    E,
    T: GridTopology,
    M: EdgeMode,
    Q: Fn(&M::Value<E>) -> bool + ?Sized,
>(
    _graph: &'a GridGraph<N, E, T, M>,
    _query: &'a Q,
) -> GridMatches<'a, N, E, T, M, Q, BorderId> {
    GridMatches {
        ids: borders(_graph),
        query: _query,
    }
}

pub(super) fn search_nodes<'a, N, E, T: GridTopology, M: EdgeMode, Q: Fn(&N) -> bool + ?Sized>(
    _graph: &'a GridGraph<N, E, T, M>,
    _query: &'a Q,
) -> Result<GridMatches<'a, N, E, T, M, Q, GridCoord>, std::convert::Infallible> {
    Ok(search_tiles(_graph, _query))
}

pub(super) fn tile<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &GridGraph<N, E, T, M>,
    _coord: GridCoord,
) -> Option<&N> {
    if !contains(&_graph.extent, _coord) {
        return None;
    }
    let index = to_index(_graph, _coord);
    Some(&_graph.tile_blocks[index / 4][index % 4])
}

pub(super) fn tile_mut<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &mut GridGraph<N, E, T, M>,
    _coord: GridCoord,
) -> Option<&mut N> {
    if !contains(&_graph.extent, _coord) {
        return None;
    }
    let index = to_index(_graph, _coord);
    Some(&mut _graph.tile_blocks[index / 4][index % 4])
}

pub(super) fn neighbor<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &GridGraph<N, E, T, M>,
    _coord: GridCoord,
    _direction: T::Direction,
) -> Option<GridCoord> {
    if !contains(&_graph.extent, _coord) {
        return None;
    }
    let (a, b) = T::offset(_direction);
    let target = GridCoord {
        a: _coord.a.checked_add(a)?,
        b: _coord.b.checked_add(b)?,
    };
    contains(&_graph.extent, target).then_some(target)
}

pub(super) fn border<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &GridGraph<N, E, T, M>,
    _coord: GridCoord,
    _direction: T::Direction,
) -> Option<&M::Value<E>> {
    let (block, slot) = border_location::<T>(&_graph.extent, _coord, _direction)?;
    T::block_get(_graph.edge_blocks.get(block)?, slot)
}

pub(super) fn border_mut<N, E, T: GridTopology, M: EdgeMode>(
    _graph: &mut GridGraph<N, E, T, M>,
    _coord: GridCoord,
    _direction: T::Direction,
) -> Option<&mut M::Value<E>> {
    let (block, slot) = border_location::<T>(&_graph.extent, _coord, _direction)?;
    T::block_get_mut(_graph.edge_blocks.get_mut(block)?, slot)
}
