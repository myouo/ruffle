use crate::descriptors::Descriptors;
use crate::globals::Globals;
use fnv::FnvHashMap;
use std::fmt::{Debug, Formatter};
use std::ops::Deref;
use std::sync::{Arc, Mutex, Weak};

type PoolInner<T> = Mutex<Vec<T>>;
type Constructor<Type, Description> = Box<dyn Fn(&Descriptors, &Description) -> Type>;

#[derive(Debug, Default)]
pub struct TexturePool {
    pools: FnvHashMap<
        TextureKey,
        (
            u64,
            BufferPool<(wgpu::Texture, wgpu::TextureView), AlwaysCompatible>,
        ),
    >,
    globals_cache: FnvHashMap<GlobalsKey, (u64, Arc<Globals>)>,
    current_frame: u64,
}

impl TexturePool {
    pub fn new() -> Self {
        Default::default()
    }

    /// Advance the frame counter and drop pooled textures & cached globals that have
    /// remained unused for more than `max_idle_frames` frames, cap excess idle textures
    /// per bucket to `max_idle_per_bucket`, and enforce a strict LRU total idle VRAM
    /// byte ceiling (`max_idle_bytes`) so animated filter/CAB size churn can never blow VRAM.
    pub fn end_frame(
        &mut self,
        max_idle_frames: u64,
        max_idle_per_bucket: usize,
        max_idle_bytes: u64,
    ) {
        self.current_frame = self.current_frame.wrapping_add(1);
        let now = self.current_frame;
        let mut total_idle_bytes: u64 = 0;

        self.pools.retain(|key, (last_used, pool)| {
            if now.saturating_sub(*last_used) <= max_idle_frames {
                if let Ok(mut guard) = pool.available.lock() {
                    if guard.len() > max_idle_per_bucket {
                        guard.truncate(max_idle_per_bucket);
                    }
                    total_idle_bytes = total_idle_bytes
                        .saturating_add(key.estimated_bytes().saturating_mul(guard.len() as u64));
                }
                return true;
            }
            // Drop any idle GPU textures currently sitting in the pool; if no external
            // PoolEntry still holds a handle, drop the bucket itself.
            if let Ok(mut guard) = pool.available.lock() {
                guard.clear();
            }
            Arc::strong_count(&pool.available) > 1
        });

        // Hard LRU VRAM ceiling: evict oldest idle texture buckets first until within budget.
        self.trim_idle_bytes_known(total_idle_bytes, max_idle_bytes);

        self.globals_cache
            .retain(|_, (last_used, _)| now.saturating_sub(*last_used) <= max_idle_frames);
        const MAX_GLOBALS_CACHE_ENTRIES: usize = 64;
        if self.globals_cache.len() > MAX_GLOBALS_CACHE_ENTRIES {
            let mut entries: Vec<(GlobalsKey, u64)> = self
                .globals_cache
                .iter()
                .map(|(k, (last_used, _))| (*k, *last_used))
                .collect();
            entries.sort_unstable_by_key(|&(_, last_used)| last_used);
            let to_drop = self.globals_cache.len() - MAX_GLOBALS_CACHE_ENTRIES;
            for (k, _) in entries.into_iter().take(to_drop) {
                self.globals_cache.remove(&k);
            }
        }
    }

    /// Enforce an immediate LRU VRAM ceiling on idle pooled textures (e.g. mid-frame during
    /// large `cacheAsBitmap` bursts so peak simultaneous VRAM stays bounded).
    pub fn trim_idle_bytes(&mut self, max_idle_bytes: u64) {
        let mut total_idle_bytes: u64 = 0;
        for (key, (_, pool)) in &self.pools {
            if let Ok(guard) = pool.available.lock() {
                total_idle_bytes = total_idle_bytes
                    .saturating_add(key.estimated_bytes().saturating_mul(guard.len() as u64));
            }
        }
        self.trim_idle_bytes_known(total_idle_bytes, max_idle_bytes);
    }

    fn trim_idle_bytes_known(&mut self, mut total_idle_bytes: u64, max_idle_bytes: u64) {
        if total_idle_bytes <= max_idle_bytes {
            return;
        }
        let mut candidates: Vec<(TextureKey, u64, u64)> = self
            .pools
            .iter()
            .filter_map(|(key, (last_used, pool))| {
                let count = pool.available.lock().ok()?.len() as u64;
                if count == 0 {
                    return None;
                }
                Some((*key, *last_used, key.estimated_bytes().saturating_mul(count)))
            })
            .collect();
        candidates.sort_unstable_by_key(|&(_, last_used, _)| last_used);

        for (key, _, bytes) in candidates {
            if total_idle_bytes <= max_idle_bytes {
                break;
            }
            let remove_bucket = if let Some((_, pool)) = self.pools.get(&key) {
                if let Ok(mut guard) = pool.available.lock() {
                    guard.clear();
                }
                Arc::strong_count(&pool.available) <= 1
            } else {
                false
            };
            if remove_bucket {
                self.pools.remove(&key);
            }
            total_idle_bytes = total_idle_bytes.saturating_sub(bytes);
        }
    }

    pub fn current_frame(&self) -> u64 {
        self.current_frame
    }

    /// Immediately release all currently idle pooled textures and cached `Globals` buffers
    /// (for example when the game window is minimized or occluded).
    pub fn clear_idle(&mut self) {
        self.pools.retain(|_, (_, pool)| {
            if let Ok(mut guard) = pool.available.lock() {
                guard.clear();
            }
            Arc::strong_count(&pool.available) > 1
        });
        self.globals_cache.clear();
    }

    pub fn get_texture(
        &mut self,
        descriptors: &Descriptors,
        size: wgpu::Extent3d,
        usage: wgpu::TextureUsages,
        format: wgpu::TextureFormat,
        sample_count: u32,
    ) -> PoolEntry<(wgpu::Texture, wgpu::TextureView), AlwaysCompatible> {
        let key = TextureKey {
            size,
            usage,
            format,
            sample_count,
        };
        let now = self.current_frame;
        let entry = self.pools.entry(key).or_insert_with(|| {
            let label = if cfg!(feature = "render_debug_labels") {
                use std::sync::atomic::{AtomicU32, Ordering};
                static ID_COUNT: AtomicU32 = AtomicU32::new(0);
                let id = ID_COUNT.fetch_add(1, Ordering::Relaxed);
                create_debug_label!("Pooled texture {}", id)
            } else {
                None
            };
            (
                now,
                BufferPool::new(Box::new(move |descriptors, _description| {
                    let texture = descriptors.device.create_texture(&wgpu::TextureDescriptor {
                        label: label.as_deref(),
                        size,
                        mip_level_count: 1,
                        sample_count,
                        dimension: wgpu::TextureDimension::D2,
                        format,
                        view_formats: &[format],
                        usage,
                    });
                    let view = texture.create_view(&Default::default());
                    (texture, view)
                })),
            )
        });
        entry.0 = now;
        entry.1.take(descriptors, AlwaysCompatible)
    }

    pub fn get_globals(
        &mut self,
        descriptors: &Descriptors,
        viewport_width: u32,
        viewport_height: u32,
    ) -> Arc<Globals> {
        let now = self.current_frame;
        let entry = self
            .globals_cache
            .entry(GlobalsKey {
                viewport_width,
                viewport_height,
            })
            .or_insert_with(|| {
                (
                    now,
                    Arc::new(Globals::new(
                        &descriptors.device,
                        &descriptors.bind_layouts.globals,
                        viewport_width,
                        viewport_height,
                    )),
                )
            });
        entry.0 = now;
        entry.1.clone()
    }
}

#[derive(Copy, Clone, Debug, Hash, Eq, PartialEq)]
struct TextureKey {
    size: wgpu::Extent3d,
    usage: wgpu::TextureUsages,
    format: wgpu::TextureFormat,
    sample_count: u32,
}

impl TextureKey {
    fn estimated_bytes(&self) -> u64 {
        let bpp = self.format.block_copy_size(None).unwrap_or(4) as u64;
        (self.size.width as u64)
            .saturating_mul(self.size.height as u64)
            .saturating_mul(bpp)
            .saturating_mul(self.sample_count.max(1) as u64)
    }
}

#[derive(Copy, Clone, Debug, Hash, Eq, PartialEq)]
struct GlobalsKey {
    viewport_width: u32,
    viewport_height: u32,
}

pub trait BufferDescription: Clone + Debug {
    type Cost: Ord;

    /// If the potential buffer represented by this description (`self`)
    /// fits another existing buffer and its description (`other`),
    /// return the cost to use that buffer instead of making a new one.
    ///
    /// Cost is an arbitrary unit, but lower is better.
    /// None means that the other buffer cannot be used in place of this one.
    fn cost_to_use(&self, other: &Self) -> Option<Self::Cost>;
}

#[derive(Clone, Debug)]
pub struct AlwaysCompatible;

impl BufferDescription for AlwaysCompatible {
    type Cost = ();

    fn cost_to_use(&self, _other: &Self) -> Option<()> {
        Some(())
    }
}

pub struct BufferPool<Type, Description: BufferDescription> {
    available: Arc<PoolInner<(Type, Description)>>,
    constructor: Constructor<Type, Description>,
}

impl<Type, Description: BufferDescription> Debug for BufferPool<Type, Description> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BufferPool").finish()
    }
}

impl<Type, Description: BufferDescription> BufferPool<Type, Description> {
    pub fn new(constructor: Constructor<Type, Description>) -> Self {
        Self {
            available: Arc::new(Mutex::new(vec![])),
            constructor,
        }
    }

    pub fn clear_idle(&self) {
        if let Ok(mut guard) = self.available.lock() {
            guard.clear();
        }
    }

    pub fn take(
        &self,
        descriptors: &Descriptors,
        description: Description,
    ) -> PoolEntry<Type, Description> {
        let mut guard = self
            .available
            .lock()
            .expect("Should not be able to lock recursively");
        let mut best: Option<(Description::Cost, usize)> = None;
        for i in 0..guard.len() {
            if let Some(cost) = description.cost_to_use(&guard[i].1) {
                if let Some(best) = &mut best {
                    if best.0 > cost {
                        *best = (cost, i);
                    }
                } else if best.is_none() {
                    best = Some((cost, i));
                }
            }
        }

        let (item, used_description) = if let Some((_, best)) = best {
            guard.swap_remove(best)
        } else {
            let item = (self.constructor)(descriptors, &description);
            (item, description)
        };
        PoolEntry {
            item: Some(item),
            description: used_description,
            pool: Arc::downgrade(&self.available),
        }
    }
}

pub struct PoolEntry<Type, Description: BufferDescription> {
    item: Option<Type>,
    description: Description,
    pool: Weak<PoolInner<(Type, Description)>>,
}

impl<Type: PartialEq, Description: BufferDescription> PartialEq for PoolEntry<Type, Description> {
    fn eq(&self, other: &Self) -> bool {
        Weak::ptr_eq(&self.pool, &other.pool) && self.item.eq(&other.item)
    }
}

impl<Type, Description: BufferDescription> Debug for PoolEntry<Type, Description>
where
    Type: Debug,
{
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("PoolEntry").field(&self.item).finish()
    }
}

impl<Type, Description: BufferDescription> Drop for PoolEntry<Type, Description> {
    fn drop(&mut self) {
        if let Some(item) = self.item.take()
            && let Some(pool) = self.pool.upgrade()
        {
            pool.lock()
                .expect("Should not be able to lock recursively")
                .push((item, self.description.clone()))
        }
    }
}

impl<Type, Description: BufferDescription> Deref for PoolEntry<Type, Description> {
    type Target = Type;

    fn deref(&self) -> &Self::Target {
        self.item.as_ref().expect("Item should exist until dropped")
    }
}
