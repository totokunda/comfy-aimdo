#include "plat.h"
#include "thread-plat.h"
#include "vrambuf.h"

#define VMM_HASH_SHIFT  21

/* Phase 1 deferred-destroy queue.
 *
 * Background: torch's pluggable allocator API bypasses the CUDACachingAllocator
 * stream-tracked free path. If we destroy the VRAM mapping in free_fn synchronously,
 * kernels still using it on `stream` segfault later. Wrapping every free in a full
 * cuCtxSynchronize works but serializes everything.
 *
 * Phase 1 strategy: in free_fn, attach a CUDA event to the freeing stream and push
 * (buf, event) onto a pending list. In alloc_fn, drain any pending entries whose
 * event has signaled before reserving new VAS. Lazy reclaim only — no background
 * thread yet. If the queue grows past a soft cap, force-drain the oldest with
 * cuEventSynchronize so we don't unbounded-grow the VAS reservation. */
#define PENDING_DESTROY_SOFT_CAP   1024

typedef struct PendingDestroy {
    VramBuffer *buf;
    CUevent ev;
    struct PendingDestroy *next;
} PendingDestroy;

static PendingDestroy *g_pending_head = NULL;
static PendingDestroy *g_pending_tail = NULL;
static size_t g_pending_count = 0;
static Mutex g_pending_mutex = NULL;

static void pending_mutex_init_once(void) {
    if (!g_pending_mutex) {
        g_pending_mutex = mutex_create();
    }
}

/* Caller must hold g_pending_mutex. */
static void pending_destroy_entry(PendingDestroy *pd) {
    if (pd->ev) {
        cuEventDestroy(pd->ev);
    }
    if (pd->buf) {
        vrambuf_destroy(pd->buf);
    }
    free(pd);
}

/* Reap entries whose stream has finished. Called from alloc_fn at the top so
 * VAS reservation gets released before we try to reserve more. The events were
 * recorded in FIFO order onto possibly-different streams, so we do a full
 * walk and remove any signaled entries — not just a prefix.
 * Caller must NOT hold the mutex; we acquire it internally. */
static void pending_reap_signaled(void) {
    pending_mutex_init_once();
    mutex_lock(g_pending_mutex);

    PendingDestroy **curr = &g_pending_head;
    PendingDestroy *prev = NULL;
    while (*curr) {
        PendingDestroy *pd = *curr;
        CUresult q = pd->ev ? cuEventQuery(pd->ev) : CUDA_SUCCESS;
        if (q == CUDA_SUCCESS) {
            *curr = pd->next;
            if (g_pending_tail == pd) {
                g_pending_tail = prev;
            }
            g_pending_count--;
            pending_destroy_entry(pd);
            continue;
        }
        /* CUDA_ERROR_NOT_READY or other transient — keep entry and move on. */
        prev = pd;
        curr = &pd->next;
    }

    mutex_unlock(g_pending_mutex);
}

/* Force-drain when queue exceeds soft cap, oldest first.
 * Caller must NOT hold the mutex. */
static void pending_force_drain_until_below_cap(void) {
    pending_mutex_init_once();
    for (;;) {
        mutex_lock(g_pending_mutex);
        if (g_pending_count <= PENDING_DESTROY_SOFT_CAP) {
            mutex_unlock(g_pending_mutex);
            return;
        }
        PendingDestroy *pd = g_pending_head;
        if (!pd) {
            mutex_unlock(g_pending_mutex);
            return;
        }
        g_pending_head = pd->next;
        if (!g_pending_head) {
            g_pending_tail = NULL;
        }
        g_pending_count--;
        mutex_unlock(g_pending_mutex);

        /* Block on this entry's event outside the lock. */
        if (pd->ev) {
            cuEventSynchronize(pd->ev);
        }
        pending_destroy_entry(pd);
    }
}

void pending_destroy_drain_all(void) {
    pending_mutex_init_once();
    for (;;) {
        mutex_lock(g_pending_mutex);
        PendingDestroy *pd = g_pending_head;
        if (!pd) {
            mutex_unlock(g_pending_mutex);
            return;
        }
        g_pending_head = pd->next;
        if (!g_pending_head) {
            g_pending_tail = NULL;
        }
        g_pending_count--;
        mutex_unlock(g_pending_mutex);

        if (pd->ev) {
            cuEventSynchronize(pd->ev);
        }
        pending_destroy_entry(pd);
    }
}

static inline unsigned int vmm_hash(CUdeviceptr ptr) {
    return ((uintptr_t)(void *)ptr >> VMM_HASH_SHIFT) % VMM_HASH_SIZE;
}

void allocations_analyze() {
    size_t total_size = 0;
    int count = 0;

    log(DEBUG, "--- Allocation Analysis Start ---\n");

    for (int i = 0; i < VMM_HASH_SIZE; i++) {
        VramBuffer *entry = vmm_table[i];
        while (entry) {
            void* ptr = (void*)vrambuf_get(entry);
            size_t s = entry->allocated;

            log(DEBUG, "  [Bucket %4d] Ptr: %p | Size: %7zuk\n",
                i, ptr, s / K);

            total_size += s;
            count++;

            entry = entry->next;
        }
    }

    log(DEBUG, "%d Active Allocations for a total of %7zu MB\n", count, total_size / M);
}

SHARED_EXPORT
void *alloc_fn(size_t size, int device, cudaStream_t stream) {
    VramBuffer *entry;

    log(VERBOSE, "%s (start): size=%zuk, device=%d\n", __func__, size / K, device);

    /* Reclaim any deferred-destroy entries whose stream has finished. Cheap
     * (non-blocking cuEventQuery per entry) and keeps the live VAS bounded. */
    pending_reap_signaled();
    pending_force_drain_until_below_cap();

    if (!set_devctx_for_device(device)) {
        return NULL;
    }

    /* PyTorch occasionally requests zero-byte allocations (empty tensors).
     * cuMemAddressReserve(0) fails, so clamp to one CUDA page. */
    if (size == 0) {
        size = CUDA_PAGE_SIZE;
    }

    entry = vrambuf_create(device, size);
    if (!entry) {
        return NULL;
    }
    if (!vrambuf_grow(entry, size)) {
        vrambuf_destroy(entry);
        return NULL;
    }

    {
        unsigned int h = vmm_hash(vrambuf_get(entry));
        entry->next = vmm_table[h];
        vmm_table[h] = entry;
    }

    log(VERBOSE, "%s (return): ptr=%p\n", __func__, (void *)vrambuf_get(entry));
    return (void *)vrambuf_get(entry);
}

SHARED_EXPORT
void free_fn(void* ptr, size_t size, int device, cudaStream_t stream) {
    log_shot(DEBUG, "Pytorch is freeing VRAM ...\n");
    log(VERBOSE, "%s (start) ptr=%p size=%zuk, device=%d\n", __func__, ptr, size / K, device);
    if (ptr == NULL || !set_devctx_for_device(device)) {
        return;
    }

    /* Find and unlink the VramBuffer from the hash table. */
    VramBuffer *entry = NULL;
    for (VramBuffer **curr = &vmm_table[vmm_hash((CUdeviceptr)ptr)]; *curr; curr = &(*curr)->next) {
        if (vrambuf_get(*curr) != (CUdeviceptr)ptr || (*curr)->device != device) {
            continue;
        }
        entry = *curr;
        *curr = entry->next;
        break;
    }

    if (!entry) {
        log(ERROR, "%s could not find VRAM@%p\n", __func__, ptr);
        return;
    }

    /* Stream-ordered destroy: record an event on the freeing stream, defer
     * the actual cuMemUnmap+cuMemAddressFree until the event signals. The
     * reaper in alloc_fn picks them up lazily. */
    CUevent ev = NULL;
    CUresult ec = cuEventCreate(&ev, CU_EVENT_DISABLE_TIMING);
    if (ec != CUDA_SUCCESS || !ev) {
        log(ERROR, "%s: cuEventCreate failed (%d); falling back to ctx sync + destroy\n",
            __func__, ec);
        CHECK_CU(cuCtxSynchronize());
        vrambuf_destroy(entry);
        return;
    }
    ec = cuEventRecord(ev, (CUstream)stream);
    if (ec != CUDA_SUCCESS) {
        log(ERROR, "%s: cuEventRecord failed (%d); falling back to ctx sync + destroy\n",
            __func__, ec);
        cuEventDestroy(ev);
        CHECK_CU(cuCtxSynchronize());
        vrambuf_destroy(entry);
        return;
    }

    PendingDestroy *pd = (PendingDestroy *)calloc(1, sizeof(*pd));
    if (!pd) {
        /* Allocation failure: avoid leaking; do the sync destroy as a fallback. */
        cuEventSynchronize(ev);
        cuEventDestroy(ev);
        vrambuf_destroy(entry);
        return;
    }
    pd->buf = entry;
    pd->ev = ev;
    pd->next = NULL;

    pending_mutex_init_once();
    mutex_lock(g_pending_mutex);
    if (g_pending_tail) {
        g_pending_tail->next = pd;
    } else {
        g_pending_head = pd;
    }
    g_pending_tail = pd;
    g_pending_count++;
    mutex_unlock(g_pending_mutex);

    log(VERBOSE, "Deferred free: ptr=%p, size=%zuk, stream=%p, pending=%zu\n",
        ptr, size / K, stream, g_pending_count);
}
