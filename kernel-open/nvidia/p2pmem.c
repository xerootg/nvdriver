// SPDX-License-Identifier: MIT
/*
 * VRAM as PCI P2PDMA memory: NVMe -> VRAM O_DIRECT reads into a CUDA allocation
 * (docs/VRAM_P2PMEM.md). nvidia_rs extension with no stock-580 counterpart; off unless
 * p2pmem_max_mb > 0.
 *
 * A bind takes an nvidia_rs dma-buf (which pins the VRAM frames), registers the BAR1 ranges under
 * it that are not P2PDMA memory yet with pci_p2pdma_add_resource() (BAR1 maps VRAM 1:1, so BAR1
 * offset == FB offset), and at once allocates each new range whole out of the device's P2PDMA
 * pool: the sysfs p2pmem/allocate pool stays empty and nothing is ever published. The pages are
 * handed out only through the binding fd, which keeps the dma-buf (and so the pin) until no page
 * of it is in use. Linux 6.8 cannot remove a P2PDMA range before unbind, so the ranges ("runs")
 * stay registered and later binds reuse them, up to the cap.
 *
 * Page references: a P2PDMA page owned by a run rests at refcount 1, which the run sets itself
 * when the pool hands its pages out at 0 (kernels after the ZONE_DEVICE refcount rework; 6.8
 * hands them out at 1). A mapping adds one per PTE (vm_insert_page, never balanced by a put here,
 * unlike p2pmem_alloc_mmap()), O_DIRECT adds GUP_PIN_COUNTING_BIAS per pin; neither can bring it
 * to 0, so the page never goes back to the pool behind the run's back. A page is idle at exactly
 * 1. Only one live binding may map a frame, so a busy page is always the binding's own.
 *
 * Memory type: while p2pmem_max_mb > 0, every GPU holds a WC memtype reservation over its whole
 * BAR1 from probe to removal, so every run (memremap_pages() reserves non-strictly) and every later
 * CPU mapping of BAR1 resolves to WC, and no mapping straddles two memory types.
 */
#include <linux/anon_inodes.h>
#include <linux/capability.h>
#include <linux/delay.h>
#include <linux/dma-buf.h>
#include <linux/err.h>
#include <linux/file.h>
#include <linux/fs.h>
#include <linux/io.h>
#include <linux/jiffies.h>
#include <linux/list.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/pci.h>
#include <linux/pci-p2pdma.h>
#include <linux/pm_runtime.h>
#include <linux/sched.h>
#include <linux/slab.h>
#include <linux/workqueue.h>
#include "dmabuf_p2p.h"
#include "p2pmem.h"
#include "pci_adapter.h"
#include "vma_compat.h"

static uint p2pmem_max_mb;
module_param(p2pmem_max_mb, uint, 0444);
MODULE_PARM_DESC(p2pmem_max_mb,
                 "Max VRAM per GPU registered as PCI P2PDMA pages for NVMe->VRAM binds, MiB, 2 MiB multiple (default: 0 = off)");

/* Bind needs PCI P2PDMA, FOLL_PCI_P2PDMA (6.2+, so the block layer pins the pages for O_DIRECT)
 * and anon_inode_create_getfile() (a private inode, so a binding's address_space is its own). */
#if defined(NV_RS_HAVE_P2PMEM_BIND) && IS_ENABLED(CONFIG_PCI_P2PDMA)

#define NV_RS_P2PMEM_GRANULE (2ULL << 20)
#define NV_RS_P2PMEM_MAX_RUNS 1024u
/* release and removal re-check a busy binding this often, and log this often */
#define NV_RS_P2PMEM_POLL_MS 100u
#define NV_RS_P2PMEM_LOG_SECS 10u

/* nv_rs_core::gpu::p2pmem::plan */
extern int nv_rs_p2pmem_plan(const struct nv_rs_p2pmem_range *runs, u32 num_runs,
                             const struct nv_rs_p2pmem_range *extents, u32 num_extents,
                             u64 registered, u64 cap, struct nv_rs_p2pmem_range *out,
                             u32 max_out, u32 *out_count, u64 *out_added);
/* nv_rs_core::gpu::p2pmem::overlaps_any */
extern int nv_rs_p2pmem_overlaps(const struct nv_rs_p2pmem_range *a, u32 num_a,
                                 const struct nv_rs_p2pmem_range *b, u32 num_b);

struct nv_rs_p2pmem_gpu {
    struct list_head list; /* nv_rs_p2pmem_gpus */
    struct pci_dev *pdev;  /* referenced */
    /* the WC memtype reservation over all of BAR1, held from nv_rs_p2pmem_add_pdev() on */
    resource_size_t wc_base, wc_size;
    /* the pool hands pages out at refcount 0, so each run set its pages to 1 (and gives them
     * back at 0); decided by the first run */
    bool rest_zero;
    /* [NV_RS_P2PMEM_MAX_RUNS] each: the registered runs as BAR1 offsets, their whole-run pool
     * allocation (NULL when poisoned), and for a poisoned run the dma-buf that keeps the frames
     * under it out of CUDA's hands until the GPU goes */
    struct nv_rs_p2pmem_range *runs;
    void **virt;
    struct dma_buf **held;
    u32 num_runs;
    u64 registered;
    struct list_head bindings;
};

/* Idle checks of released bindings. Its own queue so module exit can flush the last one, which
 * runs in this module after dropping the dma-buf (and with it the module reference). */
static struct workqueue_struct *nv_rs_p2pmem_wq;

struct nv_rs_p2pmem_binding {
    /* on its GPU's bindings, or on a removal's list; empty once detached */
    struct list_head list;
    struct mutex lock; /* `revoked` against mmap */
    struct dma_buf *dmabuf; /* holds the pins; NULL once dropped */
    struct pci_dev *pdev; /* referenced; holds a runtime-PM reference while dmabuf is set */
    struct nv_rs_dmabuf_extent *extents;
    struct nv_rs_p2pmem_range *ranges; /* the extents as BAR1 offsets */
    u32 num_extents;
    u64 size;
    struct address_space *mapping; /* the binding file's own; valid while !closed */
    bool revoked;  /* under lock: mmap refused */
    /* under nv_rs_p2pmem_lock: */
    bool revoking; /* a GPU removal owns it */
    bool closed;   /* the file was released */
    bool detached; /* dropped by a removal, on no list */
    struct delayed_work idle_work;
    unsigned long busy_since;
    unsigned long last_log;
};

/* Guards nv_rs_p2pmem_gpus, every nv_rs_p2pmem_gpu and the list/state fields of bindings. */
static DEFINE_MUTEX(nv_rs_p2pmem_lock);
static LIST_HEAD(nv_rs_p2pmem_gpus);
static LIST_HEAD(nv_rs_p2pmem_removals);

static u64 nv_rs_p2pmem_cap(void)
{
    return ((u64)p2pmem_max_mb << 20) & ~(NV_RS_P2PMEM_GRANULE - 1);
}

static struct page *nv_rs_p2pmem_page(const struct nv_rs_dmabuf_extent *e, u64 pos)
{
    return pfn_to_page(PHYS_PFN(e->bar1_phys + (phys_addr_t)pos));
}

/* No page of the binding is mapped or pinned by anyone (see the header comment). */
static bool nv_rs_p2pmem_idle(const struct nv_rs_p2pmem_binding *b)
{
    u32 i;

    for (i = 0; i < b->num_extents; i++) {
        const struct nv_rs_dmabuf_extent *e = &b->extents[i];
        u64 pos;

        for (pos = 0; pos < e->size; pos += PAGE_SIZE) {
            if (page_ref_count(nv_rs_p2pmem_page(e, pos)) != 1)
                return false;
        }
        cond_resched();
    }
    return true;
}

static void nv_rs_p2pmem_free_binding(struct nv_rs_p2pmem_binding *b)
{
    kvfree(b->extents);
    kvfree(b->ranges);
    if (b->pdev)
        pci_dev_put(b->pdev);
    mutex_destroy(&b->lock);
    kfree(b);
}

/* Drop what keeps a binding's frames and its GPU up: the dma-buf (the pins) and the runtime-PM
 * reference the bind took. */
static void nv_rs_p2pmem_drop_dmabuf(struct nv_rs_p2pmem_binding *b, struct dma_buf *dmabuf)
{
    if (!dmabuf)
        return;
    dma_buf_put(dmabuf);
    pm_runtime_put(&b->pdev->dev);
}

static void nv_rs_p2pmem_log_busy(struct nv_rs_p2pmem_binding *b, const char *what)
{
    if (time_before(jiffies, b->last_log + NV_RS_P2PMEM_LOG_SECS * HZ))
        return;
    b->last_log = jiffies;
    pr_warn("nvidia_rs: p2pmem %s: %llu-byte binding still has pages in use after %u s\n",
            what, b->size, jiffies_to_msecs(jiffies - b->busy_since) / 1000);
}

/* After the binding file's release: drop the dma-buf once no page is in use, so the pin outlives
 * every DMA into its frames (an async O_DIRECT can hold GUP pins after munmap). */
static void nv_rs_p2pmem_idle_work_fn(struct work_struct *work)
{
    struct nv_rs_p2pmem_binding *b =
        container_of(to_delayed_work(work), struct nv_rs_p2pmem_binding, idle_work);
    struct dma_buf *dmabuf;

    mutex_lock(&nv_rs_p2pmem_lock);
    if (b->revoking) {
        /* the removal drops the dma-buf and frees the binding */
        mutex_unlock(&nv_rs_p2pmem_lock);
        return;
    }
    if (!nv_rs_p2pmem_idle(b)) {
        nv_rs_p2pmem_log_busy(b, "release");
        mutex_unlock(&nv_rs_p2pmem_lock);
        queue_delayed_work(nv_rs_p2pmem_wq, &b->idle_work, msecs_to_jiffies(NV_RS_P2PMEM_POLL_MS));
        return;
    }
    list_del_init(&b->list);
    dmabuf = b->dmabuf;
    b->dmabuf = NULL;
    mutex_unlock(&nv_rs_p2pmem_lock);
    nv_rs_p2pmem_drop_dmabuf(b, dmabuf);
    nv_rs_p2pmem_free_binding(b);
}

/* Last fput, so after the last munmap (a VMA holds its file). */
static int nv_rs_p2pmem_release(struct inode *inode, struct file *file)
{
    struct nv_rs_p2pmem_binding *b = file->private_data;
    bool free_now, wait_idle;

    (void)inode;
    mutex_lock(&nv_rs_p2pmem_lock);
    b->closed = true;
    b->mapping = NULL;
    free_now = b->detached;
    /* a removal that owns it frees it; nothing may be queued behind its back */
    wait_idle = !b->detached && !b->revoking;
    if (wait_idle) {
        b->busy_since = jiffies;
        b->last_log = jiffies;
        queue_delayed_work(nv_rs_p2pmem_wq, &b->idle_work, 0);
    }
    mutex_unlock(&nv_rs_p2pmem_lock);
    if (free_now)
        nv_rs_p2pmem_free_binding(b);
    return 0;
}

/* Pages are inserted at mmap time, so a split would leave a VMA this code never sized. */
static int nv_rs_p2pmem_may_split(struct vm_area_struct *vma, unsigned long addr)
{
    (void)vma;
    (void)addr;
    return -EINVAL;
}

static const struct vm_operations_struct nv_rs_p2pmem_vm_ops = {
    .may_split = nv_rs_p2pmem_may_split,
};

/* Every page is inserted here, in dma-buf offset order. A revoke racing this mmap may zap before
 * the kernel links the VMA; the revoke therefore keeps zapping until every page is idle. */
static int nv_rs_p2pmem_mmap(struct file *file, struct vm_area_struct *vma)
{
    struct nv_rs_p2pmem_binding *b = file->private_data;
    u64 len = (u64)(vma->vm_end - vma->vm_start);
    unsigned long addr = vma->vm_start;
    u64 off, cursor = 0;
    int ret = 0;
    u32 i;

    if (!(vma->vm_flags & VM_MAYSHARE))
        return -EINVAL;
    if (vma->vm_pgoff >= (b->size >> PAGE_SHIFT))
        return -EINVAL;
    off = (u64)vma->vm_pgoff << PAGE_SHIFT;
    if (len == 0 || len > b->size - off)
        return -EINVAL;

    /* no VM_IO / VM_PFNMAP: GUP (O_DIRECT) must reach the struct pages */
    nv_rs_vm_flags_set(vma, VM_DONTCOPY | VM_DONTEXPAND | VM_DONTDUMP);
    vma->vm_page_prot = pgprot_writecombine(vma->vm_page_prot);
    vma->vm_ops = &nv_rs_p2pmem_vm_ops;
    vma->vm_private_data = b;

    mutex_lock(&b->lock);
    if (b->revoked) {
        ret = -ENODEV;
        goto out;
    }
    for (i = 0; i < b->num_extents && addr < vma->vm_end; i++) {
        const struct nv_rs_dmabuf_extent *e = &b->extents[i];
        u64 pos;

        if (off >= cursor + e->size) {
            cursor += e->size;
            continue;
        }
        for (pos = off > cursor ? off - cursor : 0; pos < e->size && addr < vma->vm_end;
             pos += PAGE_SIZE, addr += PAGE_SIZE) {
            ret = vm_insert_page(vma, addr, nv_rs_p2pmem_page(e, pos));
            if (ret)
                goto out;
        }
        cursor += e->size;
        cond_resched();
    }
out:
    mutex_unlock(&b->lock);
    return ret;
}

static const struct file_operations nv_rs_p2pmem_fops = {
    .owner = THIS_MODULE,
    .mmap = nv_rs_p2pmem_mmap,
    .release = nv_rs_p2pmem_release,
};

static bool nv_rs_p2pmem_removing_locked(struct pci_dev *pdev)
{
    struct nv_rs_p2pmem_removal *r;

    lockdep_assert_held(&nv_rs_p2pmem_lock);
    list_for_each_entry(r, &nv_rs_p2pmem_removals, list) {
        if (r->pdev == pdev)
            return true;
    }
    return false;
}

static struct nv_rs_p2pmem_gpu *nv_rs_p2pmem_gpu_find_locked(struct pci_dev *pdev)
{
    struct nv_rs_p2pmem_gpu *g;

    lockdep_assert_held(&nv_rs_p2pmem_lock);
    list_for_each_entry(g, &nv_rs_p2pmem_gpus, list) {
        if (g->pdev == pdev)
            return g;
    }
    return NULL;
}

static void nv_rs_p2pmem_gpu_free(struct nv_rs_p2pmem_gpu *g)
{
    kvfree(g->runs);
    kvfree(g->virt);
    kvfree(g->held);
    pci_dev_put(g->pdev);
    kfree(g);
}

void nv_rs_p2pmem_add_pdev(struct pci_dev *pdev)
{
    int bar = nv_rs_pci_bar_index(pdev, 1);
    struct nv_rs_p2pmem_gpu *g;
    int err;

    if (!p2pmem_max_mb || !nv_rs_p2pmem_wq)
        return;
    if (!(pci_resource_flags(pdev, bar) & IORESOURCE_MEM) || !pci_resource_len(pdev, bar))
        return;
    g = kzalloc(sizeof(*g), GFP_KERNEL);
    if (!g)
        goto fail;
    g->runs = kvcalloc(NV_RS_P2PMEM_MAX_RUNS, sizeof(*g->runs), GFP_KERNEL);
    g->virt = kvcalloc(NV_RS_P2PMEM_MAX_RUNS, sizeof(*g->virt), GFP_KERNEL);
    g->held = kvcalloc(NV_RS_P2PMEM_MAX_RUNS, sizeof(*g->held), GFP_KERNEL);
    if (!g->runs || !g->virt || !g->held)
        goto fail_free;
    /* Before any CPU mapping of BAR1 exists: a later reservation that overlaps it (user mmaps,
     * ioremaps, memremap_pages() of a run) inherits WC instead of mixing types. */
    g->wc_base = pci_resource_start(pdev, bar);
    g->wc_size = pci_resource_len(pdev, bar);
    err = arch_io_reserve_memtype_wc(g->wc_base, g->wc_size);
    if (err) {
        pci_warn(pdev, "nvidia_rs: p2pmem off for this GPU: BAR1 cannot be reserved write-combining (%d)\n",
                 err);
        goto fail_free;
    }
    g->pdev = pci_dev_get(pdev);
    INIT_LIST_HEAD(&g->bindings);
    mutex_lock(&nv_rs_p2pmem_lock);
    if (nv_rs_p2pmem_gpu_find_locked(pdev)) {
        mutex_unlock(&nv_rs_p2pmem_lock);
        arch_io_free_memtype_wc(g->wc_base, g->wc_size);
        nv_rs_p2pmem_gpu_free(g);
        return;
    }
    list_add_tail(&g->list, &nv_rs_p2pmem_gpus);
    mutex_unlock(&nv_rs_p2pmem_lock);
    pci_info(pdev, "nvidia_rs: p2pmem: up to %u MiB of VRAM may be bound; CPU mappings of BAR1 are write-combining\n",
             p2pmem_max_mb);
    return;

fail_free:
    kvfree(g->runs);
    kvfree(g->virt);
    kvfree(g->held);
    kfree(g);
fail:
    pci_warn(pdev, "nvidia_rs: p2pmem off for this GPU\n");
}

static struct page *nv_rs_p2pmem_run_page(struct pci_dev *pdev, const struct nv_rs_p2pmem_range *r,
                                          u64 pos)
{
    resource_size_t start = pci_resource_start(pdev, nv_rs_pci_bar_index(pdev, 1));

    return pfn_to_page(PHYS_PFN(start + (resource_size_t)(r->offset + pos)));
}

/* Put a freshly allocated run's pages at rest (refcount 1, see the header comment). 6.8 hands
 * P2PDMA pages out at 1; kernels after the ZONE_DEVICE refcount rework hand them out at 0 and
 * p2pmem_alloc_mmap() sets 1, as this does. Every page of every run must agree; -EIO otherwise. */
static int nv_rs_p2pmem_rest_pages_locked(struct nv_rs_p2pmem_gpu *g,
                                          const struct nv_rs_p2pmem_range *r)
{
    int want = -1;
    u64 pos;

    lockdep_assert_held(&nv_rs_p2pmem_lock);
    if (g->num_runs > 1)
        want = g->rest_zero ? 0 : 1;
    for (pos = 0; pos < r->len; pos += PAGE_SIZE) {
        int count = page_ref_count(nv_rs_p2pmem_run_page(g->pdev, r, pos));

        if (want < 0 && (count == 0 || count == 1))
            want = count;
        if (count != want) {
            pci_warn(g->pdev, "nvidia_rs: p2pmem: BAR1 offset 0x%llx came from the P2PDMA pool at refcount %d, expected %d\n",
                     r->offset + pos, count, want);
            return -EIO;
        }
        if ((pos & (NV_RS_P2PMEM_GRANULE - 1)) == 0)
            cond_resched();
    }
    g->rest_zero = want == 0;
    if (g->rest_zero) {
        for (pos = 0; pos < r->len; pos += PAGE_SIZE)
            set_page_count(nv_rs_p2pmem_run_page(g->pdev, r, pos), 1);
    }
    return 0;
}

/* Back to the pool's own resting state, before a run's pages are freed into it. The pages are
 * idle (refcount 1). */
static void nv_rs_p2pmem_unrest_pages(struct nv_rs_p2pmem_gpu *g, const struct nv_rs_p2pmem_range *r)
{
    u64 pos;

    if (!g->rest_zero)
        return;
    for (pos = 0; pos < r->len; pos += PAGE_SIZE)
        set_page_count(nv_rs_p2pmem_run_page(g->pdev, r, pos), 0);
}

/* Register one new run and take it whole out of the pool. Returns 0; -EBUSY when the pool did
 * not give back exactly the new run (another holder raced through p2pmem/allocate) or its pages
 * were not at a known refcount: the run is then poisoned and `dmabuf` (one more reference) keeps
 * its frames; another -errno when nothing was registered. */
static int nv_rs_p2pmem_add_run_locked(struct nv_rs_p2pmem_gpu *g, struct dma_buf *dmabuf,
                                       const struct nv_rs_p2pmem_range *r)
{
    struct pci_dev *pdev = g->pdev;
    int bar = nv_rs_pci_bar_index(pdev, 1);
    void *virt;
    u32 slot = g->num_runs;
    int err;

    lockdep_assert_held(&nv_rs_p2pmem_lock);
    if (slot >= NV_RS_P2PMEM_MAX_RUNS)
        return -ENOSPC;
    /* memremap_pages() reserves the range's memtype non-strictly: it inherits the GPU's BAR1 WC
     * reservation (nv_rs_p2pmem_add_pdev()). */
    err = pci_p2pdma_add_resource(pdev, bar, (size_t)r->len, r->offset);
    if (err)
        return err;

    g->runs[slot] = *r;
    g->registered += r->len;
    g->num_runs = slot + 1;

    virt = pci_alloc_p2pmem(pdev, (size_t)r->len);
    if (virt && pci_p2pmem_virt_to_bus(pdev, virt) == pci_bus_address(pdev, bar) + r->offset) {
        g->virt[slot] = virt;
        if (!nv_rs_p2pmem_rest_pages_locked(g, r))
            return 0;
        /* pages in an unknown state: keep them allocated (freed at removal), never map them */
    } else {
        if (virt)
            pci_free_p2pmem(pdev, virt, (size_t)r->len);
        pci_warn(pdev, "nvidia_rs: p2pmem: BAR1 offset 0x%llx (+0x%llx) was taken from the P2PDMA pool by another holder\n",
                 r->offset, r->len);
    }
    g->runs[slot].flags |= NV_RS_P2PMEM_RUN_POISONED;
    get_dma_buf(dmabuf);
    g->held[slot] = dmabuf;
    pci_warn(pdev, "nvidia_rs: p2pmem: BAR1 offset 0x%llx (+0x%llx) is poisoned; its VRAM stays held until the GPU is removed\n",
             r->offset, r->len);
    return -EBUSY;
}

int nv_rs_p2pmem_bind(struct nv_rs_uvm_p2pmem_bind_params *p, struct nv_rs_p2pmem_pending *pending)
{
    struct nv_rs_p2pmem_range *ranges = NULL, *plan = NULL;
    struct nv_rs_dmabuf_extent *extents = NULL;
    struct nv_rs_dmabuf_pin *pins = NULL;
    struct nv_rs_p2pmem_binding *b = NULL, *other;
    struct nv_rs_p2pmem_gpu *g;
    struct pci_dev *pdev = NULL;
    struct dma_buf *dmabuf;
    resource_size_t bar1_start;
    u32 num_extents = 0, num_pins = 0, count = 0, i;
    u64 size = 0, bar1_end = 0, added = 0;
    struct file *file;
    int fd, err;

    if (!p2pmem_max_mb)
        return -EOPNOTSUPP;
    if (!capable(CAP_SYS_ADMIN))
        return -EPERM;
    if (p->flags || p->reserved)
        return -EINVAL;

    dmabuf = nv_rs_dmabuf_get_pinned(p->dmabuf_fd, &pdev, &extents, &num_extents, &pins,
                                     &num_pins);
    if (IS_ERR(dmabuf))
        return PTR_ERR(dmabuf);

    bar1_start = pci_resource_start(pdev, nv_rs_pci_bar_index(pdev, 1));
    ranges = kvcalloc(num_extents, sizeof(*ranges), GFP_KERNEL);
    err = -ENOMEM;
    if (!ranges)
        goto out;
    err = -EINVAL;
    for (i = 0; i < num_extents; i++) {
        if (extents[i].bar1_phys < bar1_start)
            goto out;
        ranges[i].offset = (u64)(extents[i].bar1_phys - bar1_start);
        ranges[i].len = extents[i].size;
        size += extents[i].size;
        bar1_end = max_t(u64, bar1_end, ranges[i].offset + ranges[i].len);
    }
    err = nv_rs_dmabuf_pins_p2pmem_ok(pins, num_pins, bar1_end);
    if (err)
        goto out;

    b = kzalloc(sizeof(*b), GFP_KERNEL);
    err = -ENOMEM;
    if (!b)
        goto out;
    INIT_LIST_HEAD(&b->list);
    mutex_init(&b->lock);
    INIT_DELAYED_WORK(&b->idle_work, nv_rs_p2pmem_idle_work_fn);
    b->pdev = pci_dev_get(pdev);
    /* held with the dma-buf: a runtime suspend would stop BAR1 decode under the DMA */
    err = pm_runtime_resume_and_get(&pdev->dev);
    if (err)
        goto out;

    mutex_lock(&nv_rs_p2pmem_lock);
    err = -ENODEV;
    if (nv_rs_p2pmem_removing_locked(pdev) || !pci_device_is_present(pdev))
        goto out_unlock;
    g = nv_rs_p2pmem_gpu_find_locked(pdev);
    if (!g)
        goto out_unlock;
    /* one live binding per frame: the idle test counts every other user of a page as busy */
    list_for_each_entry(other, &g->bindings, list) {
        err = nv_rs_p2pmem_overlaps(ranges, num_extents, other->ranges, other->num_extents);
        if (err) {
            err = err < 0 ? err : -EBUSY;
            goto out_unlock;
        }
    }
    err = -ENOMEM;
    plan = kvcalloc(NV_RS_P2PMEM_MAX_RUNS - g->num_runs + 1, sizeof(*plan), GFP_KERNEL);
    if (!plan)
        goto out_unlock;
    err = nv_rs_p2pmem_plan(g->runs, g->num_runs, ranges, num_extents, g->registered,
                            nv_rs_p2pmem_cap(), plan, NV_RS_P2PMEM_MAX_RUNS - g->num_runs,
                            &count, &added);
    if (err)
        goto out_unlock;
    for (i = 0; i < count; i++) {
        err = nv_rs_p2pmem_add_run_locked(g, dmabuf, &plan[i]);
        if (err)
            goto out_unlock;
    }

    file = anon_inode_create_getfile("[nvidia_rs_p2pmem]", &nv_rs_p2pmem_fops, b,
                                     O_RDWR | O_CLOEXEC, NULL);
    if (IS_ERR(file)) {
        err = PTR_ERR(file);
        goto out_unlock;
    }
    fd = get_unused_fd_flags(O_CLOEXEC);
    if (fd < 0) {
        mutex_unlock(&nv_rs_p2pmem_lock);
        /* release() sees an unlisted binding without a dma-buf: nothing to wait for */
        b->detached = true;
        fput(file);
        b = NULL;
        err = fd;
        goto out_pm;
    }
    b->dmabuf = dmabuf;
    b->extents = extents;
    b->ranges = ranges;
    b->num_extents = num_extents;
    b->size = size;
    b->mapping = file->f_mapping;
    list_add_tail(&b->list, &g->bindings);
    p->size = size;
    p->registered_bytes = g->registered;
    p->added_bytes = added;
    mutex_unlock(&nv_rs_p2pmem_lock);

    pci_info(pdev, "nvidia_rs: p2pmem bind: %u extent(s), 0x%llx bytes from BAR1 0x%llx, %s 0x%llx, registered 0x%llx\n",
             num_extents, size, ranges[0].offset, added ? "added" : "reused", added,
             p->registered_bytes);
    kvfree(plan);
    kvfree(pins);
    pending->file = file;
    pending->fd = fd;
    return fd;

out_unlock:
    mutex_unlock(&nv_rs_p2pmem_lock);
out_pm:
    pm_runtime_put(&pdev->dev);
out:
    if (b)
        nv_rs_p2pmem_free_binding(b); /* extents not yet handed over: b->extents is NULL */
    kvfree(plan);
    kvfree(ranges);
    kvfree(pins);
    kvfree(extents);
    dma_buf_put(dmabuf);
    if (err != -EINVAL && err != -EOPNOTSUPP)
        pr_info_ratelimited("nvidia_rs: p2pmem bind refused: %d\n", err);
    return err;
}

void nv_rs_p2pmem_publish_fd(struct nv_rs_p2pmem_pending *pending, bool delivered)
{
    if (!pending->file)
        return;
    if (delivered) {
        fd_install(pending->fd, pending->file);
    } else {
        put_unused_fd(pending->fd);
        fput(pending->file);
    }
    pending->file = NULL;
}

void nv_rs_p2pmem_revoke_pdev(struct pci_dev *pdev, struct nv_rs_p2pmem_removal *removal)
{
    struct nv_rs_p2pmem_binding *b, *tmp;
    struct nv_rs_p2pmem_gpu *g;
    unsigned long since = jiffies, last_log = jiffies;
    LIST_HEAD(revoking);
    bool idle;
    u32 i;

    removal->pdev = pdev;
    mutex_lock(&nv_rs_p2pmem_lock);
    list_add_tail(&removal->list, &nv_rs_p2pmem_removals);
    g = nv_rs_p2pmem_gpu_find_locked(pdev);
    if (!g) {
        mutex_unlock(&nv_rs_p2pmem_lock);
        return;
    }
    list_del_init(&g->list);
    list_for_each_entry_safe(b, tmp, &g->bindings, list) {
        b->revoking = true;
        mutex_lock(&b->lock);
        b->revoked = true;
        mutex_unlock(&b->lock);
        list_move_tail(&b->list, &revoking);
    }
    mutex_unlock(&nv_rs_p2pmem_lock);

    /* Zap and re-check until every page is idle: an mmap that passed its `revoked` check before
     * the revoke links its VMA only after the first zap, and in-flight O_DIRECT holds pins. */
    for (;;) {
        idle = true;
        mutex_lock(&nv_rs_p2pmem_lock);
        list_for_each_entry(b, &revoking, list) {
            if (!b->closed && b->mapping)
                unmap_mapping_range(b->mapping, 0, 0, 1);
            if (!nv_rs_p2pmem_idle(b))
                idle = false;
        }
        mutex_unlock(&nv_rs_p2pmem_lock);
        if (idle)
            break;
        if (time_after(jiffies, last_log + NV_RS_P2PMEM_LOG_SECS * HZ)) {
            last_log = jiffies;
            pci_warn(pdev, "nvidia_rs: p2pmem revoke: pages still in use after %u s\n",
                     jiffies_to_msecs(jiffies - since) / 1000);
        }
        msleep(NV_RS_P2PMEM_POLL_MS);
    }

    list_for_each_entry_safe(b, tmp, &revoking, list) {
        struct dma_buf *dmabuf;
        bool free_now;

        /* a release already queued its idle check: it returns at once on `revoking` */
        cancel_delayed_work_sync(&b->idle_work);
        mutex_lock(&nv_rs_p2pmem_lock);
        list_del_init(&b->list);
        dmabuf = b->dmabuf;
        b->dmabuf = NULL;
        free_now = b->closed;
        b->detached = true;
        mutex_unlock(&nv_rs_p2pmem_lock);
        nv_rs_p2pmem_drop_dmabuf(b, dmabuf);
        if (free_now)
            nv_rs_p2pmem_free_binding(b);
    }

    /* Back to the pool before devres unmaps the pages (memunmap_pages() waits for the
     * references the allocations hold). Known window, as with stock p2pdma: until devres removes
     * p2pmem/allocate at unbind, root could map these pages of a dying BAR1. */
    for (i = 0; i < g->num_runs; i++) {
        if (g->virt[i]) {
            /* a poisoned run's pages may be in any state: free them as they are */
            if (!(g->runs[i].flags & NV_RS_P2PMEM_RUN_POISONED))
                nv_rs_p2pmem_unrest_pages(g, &g->runs[i]);
            pci_free_p2pmem(pdev, g->virt[i], (size_t)g->runs[i].len);
        }
        if (g->held[i])
            dma_buf_put(g->held[i]);
    }
    /* the runs' pgmaps keep their own WC entries until devres unmaps them */
    arch_io_free_memtype_wc(g->wc_base, g->wc_size);
    nv_rs_p2pmem_gpu_free(g);
}

void nv_rs_p2pmem_removal_done(struct nv_rs_p2pmem_removal *removal)
{
    mutex_lock(&nv_rs_p2pmem_lock);
    list_del(&removal->list);
    mutex_unlock(&nv_rs_p2pmem_lock);
}

int nv_rs_p2pmem_init(void)
{
    if (!p2pmem_max_mb)
        return 0;
    nv_rs_p2pmem_wq = alloc_workqueue("nvidia_rs_p2pmem", WQ_UNBOUND, 0);
    return nv_rs_p2pmem_wq ? 0 : -ENOMEM;
}

void nv_rs_p2pmem_exit(void)
{
    if (!nv_rs_p2pmem_wq)
        return;
    /* every GPU is gone, so only idle checks that already dropped their dma-buf can be left */
    destroy_workqueue(nv_rs_p2pmem_wq);
    nv_rs_p2pmem_wq = NULL;
}

#else /* !(NV_RS_HAVE_P2PMEM_BIND && CONFIG_PCI_P2PDMA) */

int nv_rs_p2pmem_init(void)
{
    return 0;
}

void nv_rs_p2pmem_exit(void)
{
}

void nv_rs_p2pmem_add_pdev(struct pci_dev *pdev)
{
    (void)pdev;
}

int nv_rs_p2pmem_bind(struct nv_rs_uvm_p2pmem_bind_params *p, struct nv_rs_p2pmem_pending *pending)
{
    (void)p;
    (void)pending;
    return -EOPNOTSUPP;
}

void nv_rs_p2pmem_publish_fd(struct nv_rs_p2pmem_pending *pending, bool delivered)
{
    (void)pending;
    (void)delivered;
}

void nv_rs_p2pmem_revoke_pdev(struct pci_dev *pdev, struct nv_rs_p2pmem_removal *removal)
{
    removal->pdev = pdev;
    INIT_LIST_HEAD(&removal->list);
}

void nv_rs_p2pmem_removal_done(struct nv_rs_p2pmem_removal *removal)
{
    (void)removal;
}

#endif
