// SPDX-License-Identifier: MIT
/*
 * nvidia_rs: export the video memory behind a CUDA device pointer as a dma-buf fd, without going through
 * libcuda's cuMemGetHandleForAddressRange (which refuses GPUs it reports DMA_BUF_SUPPORTED=0 for, e.g.
 * GeForce laptops, before asking the kernel).
 *
 * The ioctl is an nvidia_rs extension on the process's own /dev/nvidia-uvm VA-space fd, the one libcuda
 * opened. It also names an RM fd (/dev/nvidiactl) that owns the memory's RM client, as UVM's rmCtrlFd does:
 * the driver exports only memory of a client that belongs to that file. nv_rs_export_dmabuf() finds both
 * kinds of fd in /proc/self/fd and tries them in turn (libcuda opens nvidiactl several times).
 * [ptr, ptr + size) must be page aligned and lie inside one CUDA allocation (cuMemAlloc, or one cuMemMap of
 * a cuMemCreate handle). The dma-buf is backed by the GPU's BAR1 (VRAM 1:1), so PCIe peers (NVMe P2PDMA,
 * RDMA NICs) can DMA into the VRAM directly. A CPU mmap of it (NV_RS_DMABUF_ALLOW_MMAP) must be MAP_SHARED.
 */
#ifndef NV_RS_DMABUF_H
#define NV_RS_DMABUF_H

#include <dirent.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>

#define NV_RS_UVM_EXPORT_DMABUF 0x4e520001u
#define NV_RS_DMABUF_ALLOW_MMAP 0x1u

struct nv_rs_uvm_export_dmabuf_params {
    uint64_t va;     /* IN: CUDA device pointer */
    uint64_t size;   /* IN: bytes */
    uint32_t flags;  /* IN: NV_RS_DMABUF_ALLOW_MMAP */
    int32_t fd;      /* OUT: the dma-buf */
    uint32_t status; /* OUT: NV_STATUS */
    int32_t rm_fd;   /* IN: RM fd that owns the memory's client */
};

#define NV_RS_DMABUF_MAX_FDS 32

/* The open character devices named one of `names` (NULL-terminated), up to `max`. */
static inline int nv_rs_dmabuf_find_fds(const char *const *names, int *out, int max)
{
    DIR *d = opendir("/proc/self/fd");
    struct dirent *e;
    int n = 0;

    if (!d)
        return 0;
    while (n < max && (e = readdir(d)) != NULL) {
        char link[64], target[256];
        const char *base;
        struct stat st;
        ssize_t len;
        int fd, i, match = 0;

        if (e->d_name[0] < '0' || e->d_name[0] > '9')
            continue;
        fd = atoi(e->d_name);
        if (fd == dirfd(d))
            continue;
        snprintf(link, sizeof(link), "/proc/self/fd/%d", fd);
        len = readlink(link, target, sizeof(target) - 1);
        if (len <= 0)
            continue;
        target[len] = '\0';
        base = strrchr(target, '/');
        base = base ? base + 1 : target;
        for (i = 0; names[i]; i++)
            match |= strcmp(base, names[i]) == 0;
        if (match && fstat(fd, &st) == 0 && S_ISCHR(st.st_mode))
            out[n++] = fd;
    }
    closedir(d);
    return n;
}

/* Returns a dma-buf fd (>= 0), or -1 with errno set:
 *   ENODEV  no UVM fd accepted the ioctl (nvidia_rs is not the driver, or CUDA is not initialized);
 *   EINVAL  the driver refused: *nv_status (if non-null) has its NV_STATUS (0x1e: no CUDA allocation
 *           covers the range; 0x1f: bad argument; 0x56: outside BAR1; other: no RM fd of this process owns
 *           the memory);
 *   EINTR   a signal interrupted the call: retry it. */
static inline int nv_rs_export_dmabuf(uint64_t ptr, uint64_t size, uint32_t flags, uint32_t *nv_status)
{
    static const char *const uvm_names[] = { "nvidia-uvm", "nvidia-rs-uvm", NULL };
    static const char *const rm_names[] = { "nvidiactl", "nvidia-rs-rmapi-ctl", NULL };
    int uvm[NV_RS_DMABUF_MAX_FDS], rm[NV_RS_DMABUF_MAX_FDS];
    int n_uvm = nv_rs_dmabuf_find_fds(uvm_names, uvm, NV_RS_DMABUF_MAX_FDS);
    int n_rm = nv_rs_dmabuf_find_fds(rm_names, rm, NV_RS_DMABUF_MAX_FDS);
    uint32_t last_status = 0x0000001eu;
    int accepted = 0, i, j;

    if (nv_status)
        *nv_status = 0;
    for (i = 0; i < n_uvm; i++) {
        for (j = 0; j < n_rm; j++) {
            struct nv_rs_uvm_export_dmabuf_params p;

            memset(&p, 0, sizeof(p));
            p.va = ptr;
            p.size = size;
            p.flags = flags;
            p.fd = -1;
            p.rm_fd = rm[j];
            if (ioctl(uvm[i], NV_RS_UVM_EXPORT_DMABUF, &p) != 0) {
                if (errno == EINTR)
                    return -1; /* errno stays EINTR */
                break; /* not nvidia_rs (ENOTTY) or not a VA-space fd: next UVM fd */
            }
            accepted = 1;
            if (p.status == 0 && p.fd >= 0)
                return p.fd;
            last_status = p.status;
        }
    }
    if (nv_status && accepted)
        *nv_status = last_status;
    errno = accepted ? EINVAL : ENODEV;
    return -1;
}

/*
 * nvidia_rs: bind a dma-buf from nv_rs_export_dmabuf() to PCI P2PDMA pages (docs/VRAM_P2PMEM.md), so
 * O_DIRECT reads from an NVMe drive into an mmap (MAP_SHARED) of the returned binding fd DMA straight into
 * that VRAM. Needs CAP_SYS_ADMIN and the nvidia_rs module parameter p2pmem_max_mb > 0; every extent of the
 * dma-buf must be 2 MiB aligned (cuMemCreate at 2 MiB granularity gives that).
 */
#define NV_RS_UVM_P2PMEM_BIND 0x4e520002u

struct nv_rs_uvm_p2pmem_bind_params {
    int32_t dmabuf_fd;         /* IN: an nvidia_rs dma-buf */
    uint32_t flags;            /* IN: 0 */
    int32_t fd;                /* OUT: binding fd (O_CLOEXEC) */
    uint32_t reserved;         /* IN: 0 */
    uint64_t size;             /* OUT: bytes, == dma-buf size */
    uint64_t registered_bytes; /* OUT: P2PDMA bytes registered on this GPU after the call */
    uint64_t added_bytes;      /* OUT: bytes newly registered by this call (0 = all reused) */
};

/* Returns the binding fd (>= 0) with *out filled, or -1 with errno set by the driver:
 *   ENODEV      no UVM fd of this process accepted the ioctl (CUDA not initialized, or not nvidia_rs);
 *   ENOTTY      the UVM module is the stock one (nvidia_rs_uvm_bridge): no bind there;
 *   EOPNOTSUPP  p2pmem_max_mb=0, or the kernel has no PCI P2PDMA;  EPERM  not CAP_SYS_ADMIN;
 *   EINVAL      not an nvidia_rs dma-buf, an extent not 2 MiB aligned, or a compressible PTE kind;
 *   ENOSPC      the p2pmem_max_mb cap is reached;  EBUSY  another holder took part of the range. */
static inline int nv_rs_p2pmem_bind(int dmabuf_fd, struct nv_rs_uvm_p2pmem_bind_params *out)
{
    static const char *const uvm_names[] = { "nvidia-uvm", "nvidia-rs-uvm", NULL };
    int uvm[NV_RS_DMABUF_MAX_FDS];
    int n_uvm = nv_rs_dmabuf_find_fds(uvm_names, uvm, NV_RS_DMABUF_MAX_FDS);
    int i, last = ENODEV;

    for (i = 0; i < n_uvm; i++) {
        struct nv_rs_uvm_p2pmem_bind_params p;

        memset(&p, 0, sizeof(p));
        p.dmabuf_fd = dmabuf_fd;
        p.fd = -1;
        if (ioctl(uvm[i], NV_RS_UVM_P2PMEM_BIND, &p) == 0) {
            *out = p;
            return p.fd;
        }
        if (errno != EBADFD && errno != ENOTTY)
            return -1; /* the driver's answer for this dma-buf */
        last = errno;
    }
    errno = last;
    return -1;
}

#endif
