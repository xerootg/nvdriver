/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_P2PMEM_H
#define NV_RS_P2PMEM_H

#include <linux/list.h>
#include <linux/types.h>

struct file;
struct pci_dev;

/* nvidia_rs extension (not in NVIDIA's UVM ABI, docs/VRAM_P2PMEM.md): bind the VRAM behind an
 * nvidia_rs dma-buf (NV_RS_UVM_EXPORT_DMABUF or NV_ESC_EXPORT_TO_DMABUF_FD) to PCI P2PDMA pages, so
 * O_DIRECT I/O from an NVMe drive into an mmap of the returned binding fd lands in that VRAM.
 * Issued on the process's /dev/nvidia-uvm fd; opt-in with the p2pmem_max_mb module parameter.
 * Returns 0, or -errno: EOPNOTSUPP (off, or the kernel has no PCI P2PDMA), EPERM (needs
 * CAP_SYS_ADMIN), EBADF, EINVAL (not an nvidia_rs dma-buf with pins, not fully filled, an extent
 * not 2 MiB aligned, a compressible PTE kind, flags or reserved set), ENODEV (GPU going away or
 * BAR1 does not map the range 1:1, or binds are off for this GPU), ENOSPC (cap reached), EBUSY (a
 * P2PDMA range of the dma-buf is poisoned, or another live binding maps some of its frames). */
#define NV_RS_UVM_P2PMEM_BIND 0x4e520002u
struct nv_rs_uvm_p2pmem_bind_params {
    s32 dmabuf_fd;        /* IN: an nvidia_rs dma-buf */
    u32 flags;            /* IN: 0 */
    s32 fd;               /* OUT: binding fd (O_CLOEXEC); mmap it MAP_SHARED */
    u32 reserved;         /* IN: 0 */
    u64 size;             /* OUT: bytes, == dma-buf size */
    u64 registered_bytes; /* OUT: P2PDMA bytes registered on this GPU after the call */
    u64 added_bytes;      /* OUT: bytes newly registered by this call (0 = all reused) */
};

/* One BAR1 range; mirrors nv_rs_core::gpu::p2pmem::Range. */
struct nv_rs_p2pmem_range {
    u64 offset;
    u64 len;
    u32 flags; /* NV_RS_P2PMEM_RUN_POISONED on a registered run */
    u32 reserved;
};
#define NV_RS_P2PMEM_RUN_POISONED 1u

/* A binding's fd is reserved before the reply is copied to the caller and installed only once it
 * has been, as with struct nv_rs_dmabuf_pending. */
struct nv_rs_p2pmem_pending {
    struct file *file; /* NULL: nothing pending */
    int fd;
};

/* Bind `dmabuf_fd`. On success returns the reserved fd and fills the OUT fields of *p. */
int nv_rs_p2pmem_bind(struct nv_rs_uvm_p2pmem_bind_params *p, struct nv_rs_p2pmem_pending *pending);

/* After the reply copy: install the reserved fd if the reply reached the caller, else drop it. */
void nv_rs_p2pmem_publish_fd(struct nv_rs_p2pmem_pending *pending, bool delivered);

/* A PCI device that is going away, from nv_rs_p2pmem_revoke_pdev() to
 * nv_rs_p2pmem_removal_done(): no bind over it is accepted in between. Lives on the remover's
 * stack. */
struct nv_rs_p2pmem_removal {
    struct list_head list;
    struct pci_dev *pdev;
};

/* Module init (before the UVM node) and exit (after every GPU is removed): the queue of idle
 * checks of released bindings, created only when p2pmem_max_mb > 0. */
int nv_rs_p2pmem_init(void);
void nv_rs_p2pmem_exit(void);

/* GPU probe, before any CPU mapping of BAR1: when p2pmem_max_mb > 0, reserve all of BAR1 as
 * write-combining for the GPU's lifetime (so P2PDMA runs and every later BAR1 mapping share one
 * memory type) and accept binds over it. Failure only leaves binds off for this GPU. */
void nv_rs_p2pmem_add_pdev(struct pci_dev *pdev);

/* GPU removal, before nv_rs_dmabuf_revoke_pdev() and before BAR1 goes: refuse new binds, zap
 * every binding's user mappings, wait until no page of a run is in use (in-flight O_DIRECT holds
 * GUP pins after munmap), drop the bindings' dma-buf references and give the runs back to the
 * P2PDMA pool so devres can unmap them at unbind, and drop the BAR1 WC reservation. Sleeps; call
 * without nv_rs_rmapi_lock. */
void nv_rs_p2pmem_revoke_pdev(struct pci_dev *pdev, struct nv_rs_p2pmem_removal *removal);
void nv_rs_p2pmem_removal_done(struct nv_rs_p2pmem_removal *removal);

#endif /* NV_RS_P2PMEM_H */
