//! ThreadSanitizer target for the cache a replication client keeps.
//!
//! The load tasks of a client terrain read the cache on the paging threads
//! while its replicator writes to it and resets it on the main thread. Every
//! access goes through one lock, and a read hands out a copy of the payload:
//! nothing shared leaves the cache. This drives all of that at once, so TSan
//! would report a race if one of those rules broke.
//!
//! Run with:
//! ```text
//! RUSTFLAGS="-Zsanitizer=thread" cargo +nightly test -p tsan -Zbuild-std \
//!   --target x86_64-unknown-linux-gnu --test remote_block_cache
//! ```

use std::sync::{Arc, Barrier};
use std::thread;
use voxel_core::math::Vector3i;
use voxel_core::terrain::replication::{RemoteBlockCache, DEFAULT_CLIENT_CACHE_BLOCKS};

#[test]
fn readers_writers_and_resets_of_the_remote_block_cache_stay_race_free() {
    const THREADS: usize = 8;
    const ITERS: usize = 400;
    // A small cache, so that the threads keep evicting each other's blocks.
    let cache = Arc::new(RemoteBlockCache::new(64, 1 << 20));
    let start = Arc::new(Barrier::new(THREADS));
    thread::scope(|scope| {
        for thread_index in 0..THREADS {
            let cache = cache.clone();
            let start = start.clone();
            scope.spawn(move || {
                start.wait();
                for i in 0..ITERS {
                    let position = Vector3i::new(
                        (thread_index * 7 + i % 53) as i32,
                        (i % 11) as i32,
                        (thread_index + i / 3 % 17) as i32,
                    );
                    match (thread_index + i) % 4 {
                        0 => {
                            let payload = vec![(i % 251) as u8; 1 + i % 97];
                            cache.insert(position, i as u64, &payload);
                        }
                        1 => {
                            if let Some((revision, payload)) = cache.payload(position) {
                                // The revision and the payload come from one
                                // insert: the byte and the length are made
                                // from the revision.
                                assert_eq!(payload.len(), 1 + (revision % 97) as usize);
                                assert_eq!(u64::from(payload[0]), revision % 251);
                            }
                        }
                        2 => {
                            let _ = cache.revision(position);
                        }
                        _ => {
                            if i % 50 == 0 {
                                cache.clear();
                            }
                            assert!(cache.len() <= DEFAULT_CLIENT_CACHE_BLOCKS);
                        }
                    }
                }
            });
        }
    });
    assert!(cache.len() <= 64);
    cache.clear();
    assert!(cache.is_empty());
}
