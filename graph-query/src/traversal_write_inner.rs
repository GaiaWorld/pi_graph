//! 已选目标的顺序写入，以及异步在途写入的取消恢复。
use super::{AsyncWriteBatch, WriteFailure, WriteReport, WriteStep};
use std::collections::VecDeque;
use std::future::Future;

pub(super) fn select_and_write<G, T, S, A, SE, WE>(
    graph: &mut G,
    select: S,
    mut apply: A,
) -> Result<WriteReport<T, WE>, SE>
where
    G: ?Sized,
    S: FnOnce(&G) -> Result<Vec<T>, SE>,
    A: FnMut(&mut G, &T) -> Result<(), WE>,
{
    let targets = select(graph)?;
    Ok(super::write_batch(targets, |target| apply(graph, target)))
}

pub(super) fn write_batch<T, F, E>(targets: Vec<T>, mut apply: F) -> WriteReport<T, E>
where
    F: FnMut(&T) -> Result<(), E>,
{
    let mut remaining = VecDeque::from(targets);
    let mut completed = 0;
    while let Some(target) = remaining.pop_front() {
        if let Err(error) = apply(&target) {
            return WriteReport {
                completed,
                failure: Some(WriteFailure { target, error }),
                remaining,
            };
        }
        completed += 1;
    }
    WriteReport {
        completed,
        failure: None,
        remaining,
    }
}

pub(super) fn async_write_batch<T, F, U, E>(targets: Vec<T>, apply: F) -> AsyncWriteBatch<T, F, U>
where
    T: Send,
    F: FnMut(T) -> U + Send,
    U: Future<Output = Result<(), WriteFailure<T, E>>> + Send,
{
    AsyncWriteBatch {
        active: Some((targets.into(), apply)),
        completed: 0,
        step: WriteStep::Ready,
    }
}

impl<T, F, U, E> AsyncWriteBatch<T, F, U>
where
    T: Send,
    F: FnMut(T) -> U + Send,
    U: Future<Output = Result<(), WriteFailure<T, E>>> + Send,
{
    pub(super) async fn run_inner(&mut self) -> Option<WriteReport<T, E>> {
        let failure = loop {
            match &mut self.step {
                WriteStep::Ready => {
                    let (remaining, apply) = self.active.as_mut().expect("active write batch");
                    let Some(target) = remaining.pop_front() else {
                        break None;
                    };
                    self.step = WriteStep::Pending {
                        operation: Box::pin(apply(target)),
                    };
                }
                WriteStep::Pending { operation } => match operation.as_mut().await {
                    Ok(()) => {
                        self.completed += 1;
                        self.step = WriteStep::Ready;
                    }
                    Err(failure) => break Some(failure),
                },
                WriteStep::Finished => return None,
            }
        };

        self.step = WriteStep::Finished;
        let (remaining, apply) = self.active.take().expect("active write batch");
        drop(apply);
        Some(WriteReport {
            completed: self.completed,
            failure,
            remaining,
        })
    }
}
