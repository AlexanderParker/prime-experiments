//! A long job on its own thread, reporting to the UI over a channel.

use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread::{self, JoinHandle};

use crate::AnyError;

/// What a job sends: events while it runs, then its result, once.
pub enum Update<E, S> {
    Event(E),
    Ended(Result<S, String>),
}

pub struct Job<E, S> {
    cancel: Arc<AtomicBool>,
    receiver: Receiver<Update<E, S>>,
    handle: Option<JoinHandle<()>>,
}

impl<E: Send + 'static, S: Send + 'static> Job<E, S> {
    /// Start `work` on a new thread. It is given the flag that asks it to stop and the
    /// function that takes its events.
    pub fn spawn(
        name: &str,
        work: impl FnOnce(&AtomicBool, &(dyn Fn(E) + Sync)) -> Result<S, AnyError> + Send + 'static,
    ) -> io::Result<Job<E, S>> {
        let cancel = Arc::new(AtomicBool::new(false));
        let (sender, receiver) = mpsc::channel();
        let flag = Arc::clone(&cancel);
        let handle = thread::Builder::new().name(name.to_string()).spawn(move || {
            // A closed channel means the UI is gone; there is no one left to tell.
            let emit = |event: E| {
                let _ = sender.send(Update::Event(event));
            };
            let result = crate::catch_panic(|| work(&flag, &emit)).map_err(|error| error.to_string());
            let _ = sender.send(Update::Ended(result));
        })?;
        Ok(Job { cancel, receiver, handle: Some(handle) })
    }

    /// Ask the job to stop. It ends, and says so, once its threads have noticed.
    pub fn stop(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    /// The next update, if one is waiting. A job that died without a result reports a failure.
    pub fn poll(&mut self) -> Option<Update<E, S>> {
        match self.receiver.try_recv() {
            Ok(update) => Some(update),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => Some(Update::Ended(Err("the job stopped unexpectedly".to_string()))),
        }
    }

    /// Wait for the thread of a job that has ended.
    pub fn join(mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;

    /// Collect a job's updates until it ends: the number of events, and the result.
    fn run_to_end(mut job: Job<u32, &'static str>) -> (usize, Result<&'static str, String>) {
        let deadline = Instant::now() + Duration::from_secs(20);
        let mut events = 0;
        loop {
            match job.poll() {
                Some(Update::Event(_)) => events += 1,
                Some(Update::Ended(result)) => {
                    job.join();
                    return (events, result);
                }
                None => {
                    assert!(Instant::now() < deadline, "the job did not end");
                    thread::sleep(Duration::from_millis(2));
                }
            }
        }
    }

    #[test]
    fn a_job_reports_its_events_and_then_its_result() {
        let job = Job::spawn("test", |_, emit| {
            emit(1);
            emit(2);
            Ok("done")
        })
        .unwrap();

        assert_eq!(run_to_end(job), (2, Ok("done")));
    }

    #[test]
    fn a_job_that_fails_reports_the_error() {
        let job: Job<u32, &'static str> = Job::spawn("test", |_, _| Err("no good".into())).unwrap();

        assert_eq!(run_to_end(job), (0, Err("no good".to_string())));
    }

    #[test]
    fn a_job_is_told_to_stop_through_its_flag() {
        let job: Job<u32, &'static str> = Job::spawn("test", |cancel, _| {
            while !cancel.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(1));
            }
            Ok("stopped")
        })
        .unwrap();

        job.stop();

        assert_eq!(run_to_end(job), (0, Ok("stopped")));
    }

    #[test]
    fn a_job_that_panics_reports_the_panic_message() {
        let job: Job<u32, &'static str> = Job::spawn("test", |_, _| panic!("boom in the job")).unwrap();

        let (_, result) = run_to_end(job);

        let error = result.unwrap_err();
        assert!(error.contains("boom in the job"), "{error}");
    }
}
