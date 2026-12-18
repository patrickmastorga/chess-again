use std::fs::File;
use std::marker::PhantomData;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crossbeam_channel::Receiver;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use zstd::stream::read::Decoder;

use crate::encode::{DecodeError, Encodeable, Sliceable};

/// Number of batches that may sit in the queue before workers block.
const QUEUE_CAPACITY: usize = 32;

pub struct Dataloader<D, B, F>
where
    F: Fn(Vec<D>) -> B,
{
    shard: PathBuf,
    batch_size: usize,
    batch_fn: F,
    num_workers: usize,
    seed: u64,
    _batch: PhantomData<fn() -> (D, B)>,
}

impl<D, B, F> Dataloader<D, B, F>
where
    D: Encodeable + Sliceable,
    B: Send + 'static,
    F: Fn(Vec<D>) -> B + Send + Clone + 'static,
{
    pub fn new(
        shard: PathBuf,
        batch_size: usize,
        batch_fn: F,
        num_workers: usize,
        seed: u64,
    ) -> Self {
        Self {
            shard,
            batch_size,
            batch_fn,
            num_workers,
            seed,
            _batch: PhantomData,
        }
    }

    /// Decodes the shard, spawns the workers, and returns an iterator over the
    /// batches they produce. Blocks for the initial decode.
    pub fn iter(&self) -> Result<DataloaderIter<B>, LoaderError> {
        // Read and decode the shard into memory before spawning workers.
        let data = read_shard(&self.shard)?;
        let offsets = D::offsets(&data)?;

        // Generate a shuffled order of indices for the records.
        let mut order: Vec<u32> = (0..offsets.len() as u32).collect();
        order.shuffle(&mut StdRng::seed_from_u64(self.seed));

        let data: Arc<[u8]> = Arc::from(data);
        let offsets: Arc<[u32]> = Arc::from(offsets);
        let order: Arc<[u32]> = Arc::from(order);
        let cursor = Arc::new(AtomicUsize::new(0));

        let (tx, rx) = crossbeam_channel::bounded(QUEUE_CAPACITY);
        let mut handles = Vec::with_capacity(self.num_workers);

        for _ in 0..self.num_workers {
            let data = Arc::clone(&data);
            let offsets = Arc::clone(&offsets);
            let order = Arc::clone(&order);
            let cursor = Arc::clone(&cursor);
            let batch_fn = self.batch_fn.clone();
            let tx = tx.clone();
            let batch_size = self.batch_size;

            handles.push(std::thread::spawn(move || {
                loop {
                    // Fetch the next batch of indices
                    let start = cursor.fetch_add(batch_size, Ordering::Relaxed);
                    if start >= order.len() {
                        break;
                    }
                    let slots = &order[start..(start + batch_size).min(order.len())];

                    // Decode the records for the current batch of slots
                    let mut records = Vec::with_capacity(slots.len());
                    for &index in slots {
                        let offset = offsets[index as usize] as usize;
                        let bytes = &data[offset..offset + D::MAX_SIZE];
                        match D::decode(bytes) {
                            Ok((record, _)) => records.push(record),
                            Err(error) => {
                                let _ = tx.send(Err(LoaderError::Decode(error)));
                                return;
                            }
                        }
                    }

                    // Create the batch and send it to the channel
                    if tx.send(Ok(batch_fn(records))).is_err() {
                        break;
                    }
                }
            }));
        }

        // Drop the coordinator's sender so the channel disconnects once every worker has finished
        drop(tx);

        Ok(DataloaderIter {
            rx: Some(rx),
            handles,
        })
    }
}

/// Reads and decompresses a whole shard into memory.
fn read_shard(shard: &PathBuf) -> Result<Vec<u8>, LoaderError> {
    let file = File::open(shard).map_err(LoaderError::Io)?;
    let mut decoder = Decoder::new(file).map_err(LoaderError::Io)?;
    let mut data = Vec::new();
    std::io::copy(&mut decoder, &mut data).map_err(LoaderError::Io)?;
    Ok(data)
}

/// Iterator handle over the batches the workers push.
///
/// Batches arrive in whatever order the workers finish them, which is fine:
/// every record is still delivered exactly once per epoch.
pub struct DataloaderIter<B> {
    /// `None` only while the iterator is being dropped, after the receiver has
    /// been taken out to disconnect the workers.
    rx: Option<Receiver<Result<B, LoaderError>>>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl<B> Iterator for DataloaderIter<B> {
    type Item = Result<B, LoaderError>;

    fn next(&mut self) -> Option<Self::Item> {
        self.rx.as_ref()?.recv().ok()
    }
}

impl<B> Drop for DataloaderIter<B> {
    fn drop(&mut self) {
        // Drop the receiver before joining. Workers block in `send` once the
        // queue is full, and nothing drains it while the iterator is going
        // away, so joining with the receiver still alive would deadlock.
        drop(self.rx.take());

        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

#[derive(Debug)]
pub enum LoaderError {
    Io(std::io::Error),
    Decode(DecodeError),
}

impl From<DecodeError> for LoaderError {
    fn from(error: DecodeError) -> Self {
        Self::Decode(error)
    }
}

impl std::fmt::Display for LoaderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(err) => write!(f, "IO error: {}", err),
            Self::Decode(err) => write!(f, "Decode error: {}", err),
        }
    }
}

impl std::error::Error for LoaderError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Decode(err) => Some(err),
        }
    }
}
