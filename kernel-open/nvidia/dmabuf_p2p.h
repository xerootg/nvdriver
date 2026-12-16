/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_DMABUF_P2P_H
#define NV_RS_DMABUF_P2P_H

#include <linux/types.h>

struct pci_dev;
struct dma_buf;

/* Page size enum matching NVIDIA GPUDirect RDMA P2P contract (64 KiB pages). */
#define NV_RS_P2P_PAGE_SIZE_64KB 0x00010000u

/* Upper bound on RM memory objects per exported dma-buf (mirrors stock 128-per-batch
 * multi-ioctl export up to 64K chunks = 128 GiB of 2 MiB VMM allocations). */
#define NV_RS_DMABUF_MAX_OBJECTS 65536u
/* Upper bound on BAR1 extents per export call (a non-contiguous allocation has several). */
#define NV_RS_DMABUF_MAX_EXTENTS (1u << 20)

struct nv_rs_p2p_page {
    u64 physical_address;
    u32 registers_volatile;
};

struct nv_rs_p2p_page_table {
    u32 version;
    u32 page_size;
    u32 entries;
    struct nv_rs_p2p_page **pages;
};

/* One physically contiguous piece of exported video memory, as a BAR1 bus address. */
struct nv_rs_dmabuf_extent {
    phys_addr_t bar1_phys;
    u64 size;
};

/* The video backing of one exported RM memory object, pinned by the export (the Rust
 * DmabufPin): freeing the memory handle by any route leaves the frames allocated until the
 * dma-buf is released, as the original's export keeps its own reference to the memory. */
struct nv_rs_dmabuf_pin {
    u32 gpu;
    u32 scatter_id;
    u64 offset;
    u64 bytes;
};

/* Export a single GPU BAR1/VRAM window as a mainline Linux dma-buf for P2PDMA
 * (ConnectX RDMA NICs, NVMe GPUDirect Storage / io_uring, PCIe FPGAs). */
struct dma_buf *nv_rs_dmabuf_export_bar1(struct pci_dev *pdev,
                                         u64 bar1_offset,
                                         u64 size);

/* Export a single GPU BAR1/VRAM window directly as a userspace dma-buf fd. */
int nv_rs_dmabuf_export_bar1_fd(struct pci_dev *pdev,
                                u64 bar1_offset,
                                u64 size);

/* Create a new multi-extent dma-buf for NV_ESC_EXPORT_TO_DMABUF_FD (index == 0) from the first
 * num_pins objects (their pins and the extents they resolved to). Call with nv_rs_rmapi_lock
 * held, in the critical section that took the pins. On success the dma-buf owns the pins and
 * drops them when it is released; on failure they stay the caller's. Reserve its fd with
 * nv_rs_dmabuf_reserve_fd() after dropping the lock. */
struct dma_buf *nv_rs_dmabuf_export_create(struct pci_dev *pdev,
                                           u64 owner,
                                           u32 h_client,
                                           u32 gpu_id,
                                           u32 total_objects,
                                           u64 total_size,
                                           bool allow_mmap,
                                           const struct nv_rs_dmabuf_extent *extents,
                                           u32 num_extents,
                                           const struct nv_rs_dmabuf_pin *pins,
                                           u32 num_pins);

/* A new dma-buf's fd is reserved before the reply is copied to the caller and installed only once
 * it has been: a reply that does not arrive leaves no fd, and no pin, behind. */
struct nv_rs_dmabuf_pending {
    struct dma_buf *dmabuf; /* NULL: nothing pending */
    int fd;
};

/* Reserve an O_CLOEXEC fd of the caller for `dmabuf` (from nv_rs_dmabuf_export_create() or
 * nv_rs_dmabuf_export_bar1()) and keep both in `pending`; returns the fd, or a negative errno
 * after dropping the reference. */
int nv_rs_dmabuf_reserve_fd(struct nv_rs_dmabuf_pending *pending, struct dma_buf *dmabuf);

/* After the reply copy: install the reserved fd if the reply reached the caller (`delivered`),
 * else release it and the dma-buf. Nothing to do when nothing is pending. */
void nv_rs_dmabuf_publish_fd(struct nv_rs_dmabuf_pending *pending, bool delivered);

/* Append the next batch of objects (index > 0) to an in-progress dma-buf fd. Call with
 * nv_rs_rmapi_lock held, like nv_rs_dmabuf_export_create(); the same pin ownership applies. */
int nv_rs_dmabuf_export_append_fd(int fd,
                                  u64 owner,
                                  u32 h_client,
                                  u32 gpu_id,
                                  u32 total_objects,
                                  u32 index,
                                  const struct nv_rs_dmabuf_extent *extents,
                                  u32 num_extents,
                                  const struct nv_rs_dmabuf_pin *pins,
                                  u32 num_pins);

/* A PCI device that is going away, from nv_rs_dmabuf_revoke_pdev() to
 * nv_rs_dmabuf_removal_done(): no dma-buf can be created over it in between. Lives on the
 * remover's stack. */
struct nv_rs_dmabuf_removal {
    struct list_head list;
    struct pci_dev *pdev;
};

/* Revoke the exports of a PCI device that is going away: refuse new exports over it, then
 * invalidate importer mappings, wait for their fences to retire and for every mapping to be
 * unmapped, and zap CPU mappings. Call without nv_rs_rmapi_lock, so RM calls do not wait behind
 * the importers. Then, with the lock held and before the GPU leaves the RM, drop their pins
 * (nv_rs_dmabuf_drop_pdev_pins(), which never waits), and once the device is gone end the
 * removal. Freeing exported memory needs no revoke: the export's pin keeps it. */
void nv_rs_dmabuf_revoke_pdev(struct pci_dev *pdev, struct nv_rs_dmabuf_removal *removal);
void nv_rs_dmabuf_drop_pdev_pins(struct pci_dev *pdev);
void nv_rs_dmabuf_removal_done(struct nv_rs_dmabuf_removal *removal);

/* Pins handed back by released dma-bufs are dropped from a work item that takes
 * nv_rs_rmapi_lock (a dma-buf can be released with that lock held). Flush it before the RM
 * state goes away. */
void nv_rs_dmabuf_flush_unpins(void);

/* Drop pins (rmapi_node.c, over the Rust memory table); _locked: nv_rs_rmapi_lock is held. */
void nv_rs_dmabuf_unpin_pins_locked(const struct nv_rs_dmabuf_pin *pins, u32 num_pins);
void nv_rs_dmabuf_unpin_pins(const struct nv_rs_dmabuf_pin *pins, u32 num_pins);

/* For NV_RS_UVM_P2PMEM_BIND (p2pmem.c): take a reference on the nvidia_rs dma-buf `fd` and copy
 * out its BAR1 extents (in dma-buf offset order) and its pins. Refuses a dma-buf that is not
 * nvidia_rs's, the raw BAR1 export (no pins) or one not fully filled (-EINVAL), and a revoked one
 * (-ENODEV). On success *pdev is the GPU (valid while the reference is held); the caller frees
 * *extents and *pins with kvfree() and drops the reference with dma_buf_put(). The pins stay
 * held by the dma-buf for as long as the reference is. */
struct dma_buf *nv_rs_dmabuf_get_pinned(int fd, struct pci_dev **pdev,
                                        struct nv_rs_dmabuf_extent **extents, u32 *num_extents,
                                        struct nv_rs_dmabuf_pin **pins, u32 *num_pins);

/* Whether every pin may back P2PDMA pages (rmapi_node.c, under nv_rs_rmapi_lock it takes): still
 * pinned, no compressible PTE kind, and BAR1 maps VRAM 1:1 up to `bar1_end` (a BAR1 offset).
 * Returns 0 or -EINVAL / -ENODEV. */
int nv_rs_dmabuf_pins_p2pmem_ok(const struct nv_rs_dmabuf_pin *pins, u32 num_pins, u64 bar1_end);

/* GPUDirect RDMA P2P page-table helpers over GPU BAR1 physical bus addresses. */
int nv_rs_p2p_get_pages(struct pci_dev *pdev,
                        u64 bar1_offset,
                        u64 length,
                        struct nv_rs_p2p_page_table **page_table);
int nv_rs_p2p_put_pages(struct nv_rs_p2p_page_table *page_table);
int nv_rs_p2p_free_page_table(struct nv_rs_p2p_page_table *page_table);

#endif /* NV_RS_DMABUF_P2P_H */
