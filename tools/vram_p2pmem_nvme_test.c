// SPDX-License-Identifier: MIT
/*
 * Hardware test of NVMe -> VRAM P2PDMA reads into a CUDA allocation (docs/VRAM_P2PMEM.md).
 *
 *   1. preflight: nvidia_rs p2pmem_max_mb > 0; every --dev is an NVMe namespace or a partition of one (md,
 *      dm, loop refused: md never takes P2PDMA pages), opened O_RDONLY|O_DIRECT only; PCIe link status
 *   2. cuMemCreate/cuMemMap at 2 MiB granularity, export (NV_RS_UVM_EXPORT_DMABUF), bind
 *      (NV_RS_UVM_P2PMEM_BIND), mmap the binding MAP_SHARED
 *   3. alias: every PFN of the mapping lies in the GPU's BAR1; a per-4 KiB tag written with cuMemcpyHtoD reads
 *      back through the mapping (alias and page order)
 *   4. canary: cuMemsetD32 0xDEADBEEF over the buffer
 *   5. baselines: drop the page cache for the range; sectors read, kernel log position; reset the swiotlb
 *      high-water mark (a bounce slot is freed before pread returns, so only the high-water mark shows it)
 *   6. timed O_DIRECT pread into the mapping with --qd threads (split across --dev/--dev2)
 *   7. post-checks: sectors read grew by at least the bytes read (the NVMe did the reads), no page of the range
 *      is in the page cache (no buffered path), the swiotlb high-water mark did not move (no bounce), every
 *      PAT memtype entry over BAR1 is write-combining, no IOMMU fault / AER / DMAR / p2pdma / PAT line
 *   8. verify: a PTX FNV-1a kernel over the CUDA allocation, a full cuMemcpyDtoH and an untimed CPU O_DIRECT
 *      read must agree, and no canary word may survive where the disk has none
 *   9. bounce baseline: O_DIRECT into pinned host memory + cuMemcpyHtoD, timed; a warning when the P2P read
 *      is under half the bounce figure
 *  10. lifetime: free the CUDA allocation while the binding is mapped, fill as much freed VRAM as possible
 *      with a pattern, then every 4 KiB page of the binding must still hold the disk data (the pin holds).
 *      Then a fresh allocation is bound again, for information only (the p2pmem_max_mb cap is cumulative
 *      over the module's lifetime, so it may be refused with ENOSPC)
 *
 * Read-only on the block devices. Needs root (CAP_SYS_ADMIN, /proc/self/pagemap PFNs, /dev/kmsg).
 * Exit: 0 pass, 1 verify fail, 2 setup refused, 3 fallback / no P2P, 124 watchdog.
 *
 * Build: gcc -O2 -Wall -Wextra -pthread -o target/vram_p2pmem_nvme_test tools/vram_p2pmem_nvme_test.c -ldl
 * Run:   vram_p2pmem_nvme_test --dev /dev/nvmeXnYpZ [--dev2 /dev/nvmeAnBpC] --offset BYTES --mib N
 *                              [--qd 8] [--chunk-kib 1024] [--no-swiotlb-check] [libcuda path]
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/fs.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <time.h>
#include <unistd.h>

#include "nv_rs_dmabuf.h"

#define EXIT_VERIFY 1
#define EXIT_SETUP 2
#define EXIT_FALLBACK 3
#define WATCHDOG_SECS 120
#define GRANULE (2ull << 20)
#define TAG_MAGIC 0x5a17c0de00000000ull
#define CANARY 0xDEADBEEFu
#define FILLER 0x5EED5EEDu
#define SWIOTLB_DIR "/sys/kernel/debug/swiotlb"
#define PAT_LIST "/sys/kernel/debug/x86/pat_memtype_list"
#define FNV_WORDS_PER_BLOCK 32768ull /* 256 KiB per block */

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef uint64_t CUdeviceptr;
typedef struct { int type; int id; } CUmemLocation;
typedef struct {
    int type;
    int requestedHandleTypes;
    CUmemLocation location;
    void *win32HandleMetaData;
    struct { unsigned char compressionType, gpuDirectRDMACapable; unsigned short usage; unsigned char reserved[4]; } allocFlags;
} CUmemAllocationProp;
typedef struct { CUmemLocation location; int flags; } CUmemAccessDesc;

static CUresult (*p_cuInit)(unsigned);
static CUresult (*p_cuDeviceGet)(CUdevice *, int);
static CUresult (*p_cuDeviceGetPCIBusId)(char *, int, CUdevice);
static CUresult (*p_cuCtxCreate_v2)(CUcontext *, unsigned, CUdevice);
static CUresult (*p_cuCtxSynchronize)(void);
static CUresult (*p_cuCtxDestroy_v2)(CUcontext);
static CUresult (*p_cuMemAlloc_v2)(CUdeviceptr *, size_t);
static CUresult (*p_cuMemFree_v2)(CUdeviceptr);
static CUresult (*p_cuMemHostAlloc)(void **, size_t, unsigned);
static CUresult (*p_cuMemFreeHost)(void *);
static CUresult (*p_cuMemcpyHtoD_v2)(CUdeviceptr, const void *, size_t);
static CUresult (*p_cuMemcpyDtoH_v2)(void *, CUdeviceptr, size_t);
static CUresult (*p_cuMemsetD32_v2)(CUdeviceptr, unsigned, size_t);
static CUresult (*p_cuMemGetInfo_v2)(size_t *, size_t *);
static CUresult (*p_cuMemGetAllocationGranularity)(size_t *, const CUmemAllocationProp *, int);
static CUresult (*p_cuMemCreate)(uint64_t *, size_t, const CUmemAllocationProp *, unsigned long long);
static CUresult (*p_cuMemAddressReserve)(CUdeviceptr *, size_t, size_t, CUdeviceptr, unsigned long long);
static CUresult (*p_cuMemMap)(CUdeviceptr, size_t, size_t, uint64_t, unsigned long long);
static CUresult (*p_cuMemSetAccess)(CUdeviceptr, size_t, const CUmemAccessDesc *, size_t);
static CUresult (*p_cuMemUnmap)(CUdeviceptr, size_t);
static CUresult (*p_cuMemRelease)(uint64_t);
static CUresult (*p_cuMemAddressFree)(CUdeviceptr, size_t);
static CUresult (*p_cuModuleLoadData)(CUmodule *, const void *);
static CUresult (*p_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
static CUresult (*p_cuModuleUnload)(CUmodule);
static CUresult (*p_cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                    unsigned, void *, void **, void **);

/* One thread per block: 64-bit FNV-1a over `words` u64 words starting at block * words, into dst[block]. */
static const char fnv_ptx[] =
    ".version 7.0\n"
    ".target sm_52\n"
    ".address_size 64\n"
    ".visible .entry fnv(.param .u64 src, .param .u64 dst, .param .u64 words)\n"
    "{\n"
    "  .reg .pred p;\n"
    "  .reg .b32 bid;\n"
    "  .reg .b64 a, d, n, i, h, w, prime, blk;\n"
    "  ld.param.u64 a, [src];\n"
    "  ld.param.u64 d, [dst];\n"
    "  ld.param.u64 n, [words];\n"
    "  cvta.to.global.u64 a, a;\n"
    "  cvta.to.global.u64 d, d;\n"
    "  mov.u32 bid, %ctaid.x;\n"
    "  cvt.u64.u32 blk, bid;\n"
    "  mul.lo.u64 i, blk, n;\n"
    "  shl.b64 i, i, 3;\n"
    "  add.u64 a, a, i;\n"
    "  mov.u64 h, 0xcbf29ce484222325U;\n"
    "  mov.u64 prime, 0x100000001b3U;\n"
    "  mov.u64 i, 0;\n"
    "LOOP:\n"
    "  setp.ge.u64 p, i, n;\n"
    "  @p bra DONE;\n"
    "  ld.global.cg.u64 w, [a];\n"
    "  xor.b64 h, h, w;\n"
    "  mul.lo.u64 h, h, prime;\n"
    "  add.u64 a, a, 8;\n"
    "  add.u64 i, i, 1;\n"
    "  bra LOOP;\n"
    "DONE:\n"
    "  shl.b64 blk, blk, 3;\n"
    "  add.u64 d, d, blk;\n"
    "  st.global.u64 [d], h;\n"
    "  ret;\n"
    "}\n";

static void on_alarm(int sig)
{
    static const char msg[] = "RESULT: FAIL (watchdog timeout)\n";
    ssize_t unused = write(STDOUT_FILENO, msg, sizeof(msg) - 1);

    (void)sig;
    (void)unused;
    _exit(124);
}

#define LOAD(lib, n) do { p_##n = dlsym(lib, #n); if (!p_##n) { fprintf(stderr, "dlsym %s\n", #n); return EXIT_SETUP; } } while (0)
#define CK(e, code) do { CUresult r_ = (e); if (r_) { printf("FAIL: %s -> CUresult=%d\n", #e, r_); return (code); } } while (0)

static double now_s(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int read_file(const char *path, char *buf, size_t len)
{
    FILE *f = fopen(path, "r");
    size_t n;

    if (!f)
        return -1;
    n = fread(buf, 1, len - 1, f);
    fclose(f);
    buf[n] = '\0';
    while (n && isspace((unsigned char)buf[n - 1]))
        buf[--n] = '\0';
    return 0;
}

static long long read_ll(const char *path)
{
    char buf[64];

    if (read_file(path, buf, sizeof(buf)))
        return -1;
    return strtoll(buf, NULL, 0);
}

/* ---- block devices ---- */

struct dev {
    const char *path;
    int fd;          /* O_RDONLY | O_DIRECT */
    int buffered_fd; /* O_RDONLY, for fadvise and mincore only */
    char sysfs[PATH_MAX]; /* /sys/devices/.../<disk>[/<part>] */
    char pci[PATH_MAX];   /* the NVMe controller's PCI function in sysfs */
    unsigned long long size;
    unsigned long long expect_bytes;
    long long sectors_before;
};

static long long dev_sectors_read(const struct dev *d)
{
    char path[PATH_MAX + 8], buf[256];
    unsigned long long f[4] = { 0 };

    snprintf(path, sizeof(path), "%s/stat", d->sysfs);
    if (read_file(path, buf, sizeof(buf)) || sscanf(buf, "%llu %llu %llu", &f[0], &f[1], &f[2]) != 3)
        return -1;
    return (long long)f[2];
}

static void print_link(const char *what, const char *dir)
{
    char path[PATH_MAX + 32], speed[64] = "?", width[16] = "?", mspeed[64] = "?", mwidth[16] = "?";

    snprintf(path, sizeof(path), "%s/current_link_speed", dir);
    read_file(path, speed, sizeof(speed));
    snprintf(path, sizeof(path), "%s/current_link_width", dir);
    read_file(path, width, sizeof(width));
    snprintf(path, sizeof(path), "%s/max_link_speed", dir);
    read_file(path, mspeed, sizeof(mspeed));
    snprintf(path, sizeof(path), "%s/max_link_width", dir);
    read_file(path, mwidth, sizeof(mwidth));
    printf("link %s: %s x%s (max %s x%s) [%s]\n", what, speed, width, mspeed, mwidth, strrchr(dir, '/') + 1);
}

static int is_bdf(const char *s)
{
    unsigned a, b, c, e;
    char tail;

    return sscanf(s, "%4x:%2x:%2x.%1x%c", &a, &b, &c, &e, &tail) == 4;
}

/* Opens one device after checking it is an NVMe namespace or a partition of one. */
static int dev_open(struct dev *d, const char *path)
{
    char link[PATH_MAX], real[PATH_MAX], tmp[PATH_MAX + 16], *base, *slash;
    struct stat st;
    int flags;

    memset(d, 0, sizeof(*d));
    d->path = path;
    d->fd = d->buffered_fd = -1;
    if (stat(path, &st) || !S_ISBLK(st.st_mode)) {
        printf("SETUP: %s is not a block device\n", path);
        return -1;
    }
    snprintf(link, sizeof(link), "/sys/dev/block/%u:%u", major(st.st_rdev), minor(st.st_rdev));
    if (!realpath(link, real)) {
        printf("SETUP: %s: cannot resolve %s\n", path, link);
        return -1;
    }
    snprintf(d->sysfs, sizeof(d->sysfs), "%s", real);
    /* the namespace: the device itself, or the parent of a partition */
    snprintf(tmp, sizeof(tmp), "%s/partition", real);
    if (access(tmp, F_OK) == 0) {
        slash = strrchr(real, '/');
        *slash = '\0';
    }
    base = strrchr(real, '/') + 1;
    if (strncmp(base, "nvme", 4) != 0 || !strchr(base + 4, 'n')) {
        printf("SETUP: %s is on %s, not an NVMe namespace (md, dm and loop never take P2PDMA pages)\n", path, base);
        return -1;
    }
    /* the controller's PCI function: the last BDF component above the namespace */
    d->pci[0] = '\0';
    snprintf(tmp, sizeof(tmp), "%s", real);
    while ((slash = strrchr(tmp, '/')) != NULL && slash != tmp) {
        *slash = '\0';
        base = strrchr(tmp, '/') + 1;
        if (is_bdf(base)) {
            if (strlen(tmp) < sizeof(d->pci))
                memcpy(d->pci, tmp, strlen(tmp) + 1);
            break;
        }
    }
    d->fd = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
    d->buffered_fd = open(path, O_RDONLY | O_CLOEXEC);
    if (d->fd < 0 || d->buffered_fd < 0) {
        printf("SETUP: open %s: %s\n", path, strerror(errno));
        return -1;
    }
    flags = fcntl(d->fd, F_GETFL);
    if (flags < 0 || !(flags & O_DIRECT) || (flags & O_ACCMODE) != O_RDONLY) {
        printf("SETUP: %s: O_DIRECT read-only not in effect (F_GETFL 0x%x)\n", path, flags);
        return -1;
    }
    if (ioctl(d->fd, BLKGETSIZE64, &d->size)) {
        printf("SETUP: %s: BLKGETSIZE64: %s\n", path, strerror(errno));
        return -1;
    }
    return 0;
}

/* Pages of [off, off + len) of the device in the page cache, or -1. */
static long long dev_resident_pages(const struct dev *d, unsigned long long off, unsigned long long len)
{
    long page = sysconf(_SC_PAGESIZE);
    unsigned long long pages = len / (unsigned long long)page, i, n = 0;
    unsigned char *vec = malloc(pages ? pages : 1);
    void *m;

    if (!vec)
        return -1;
    m = mmap(NULL, len, PROT_READ, MAP_SHARED, d->buffered_fd, (off_t)off);
    if (m == MAP_FAILED) {
        free(vec);
        return -1;
    }
    if (mincore(m, len, vec)) {
        munmap(m, len);
        free(vec);
        return -1;
    }
    for (i = 0; i < pages; i++)
        n += vec[i] & 1;
    munmap(m, len);
    free(vec);
    return (long long)n;
}

/* ---- swiotlb ---- */

/* Bounce detection through the default pool's high-water mark: io_tlb_used alone cannot show a bounce,
 * whose slot is freed on dma_unmap before pread returns. */
struct swiotlb_probe {
    int state;          /* SWIOTLB_* */
    long long hiwater0; /* the mark after the reset (or as found) */
};
#define SWIOTLB_UNVERIFIED 0 /* debugfs unreadable */
#define SWIOTLB_NO_POOL 1    /* io_tlb_nslabs 0: nothing can bounce */
#define SWIOTLB_RESET 2      /* the mark was reset to 0: any allocation raises it */
#define SWIOTLB_PEAK 3       /* reset refused: only a new peak shows */

static void swiotlb_arm(struct swiotlb_probe *p)
{
    long long nslabs = read_ll(SWIOTLB_DIR "/io_tlb_nslabs");
    FILE *f;

    p->state = SWIOTLB_UNVERIFIED;
    p->hiwater0 = -1;
    if (nslabs == 0) {
        p->state = SWIOTLB_NO_POOL;
        return;
    }
    if (nslabs < 0)
        return;
    f = fopen(SWIOTLB_DIR "/io_tlb_used_hiwater", "w");
    if (f) {
        int ok = fputs("0", f) >= 0;

        ok &= fclose(f) == 0;
        p->state = ok ? SWIOTLB_RESET : SWIOTLB_PEAK;
    } else {
        p->state = SWIOTLB_PEAK;
    }
    p->hiwater0 = read_ll(SWIOTLB_DIR "/io_tlb_used_hiwater");
    if (p->hiwater0 < 0)
        p->state = SWIOTLB_UNVERIFIED;
}

/* 1: a swiotlb slot was allocated since swiotlb_arm(); 0: none; -1: unverified. Prints the evidence. */
static int swiotlb_bounced(const struct swiotlb_probe *p)
{
    long long now;

    switch (p->state) {
    case SWIOTLB_NO_POOL:
        printf("swiotlb: no pool (io_tlb_nslabs 0): nothing can bounce\n");
        return 0;
    case SWIOTLB_UNVERIFIED:
        printf("swiotlb: unverified (%s unreadable)\n", SWIOTLB_DIR);
        return -1;
    default:
        break;
    }
    now = read_ll(SWIOTLB_DIR "/io_tlb_used_hiwater");
    if (now < 0) {
        printf("swiotlb: unverified (io_tlb_used_hiwater unreadable after the read)\n");
        return -1;
    }
    printf("swiotlb io_tlb_used_hiwater: %lld -> %lld (%s)\n", p->hiwater0, now,
           p->state == SWIOTLB_RESET ? "reset before the read: any slot raises it"
                                     : "not resettable: only a new peak shows");
    return now > p->hiwater0;
}

/* ---- PAT ---- */

/* Every PAT memtype entry overlapping [lo, hi) is write-combining: 1 yes, 0 no (printed), -1 unreadable. */
static int pat_bar1_all_wc(unsigned long long lo, unsigned long long hi)
{
    FILE *f = fopen(PAT_LIST, "r");
    char line[256];
    int ok = 1, seen = 0;

    if (!f)
        return -1;
    while (fgets(line, sizeof(line), f)) {
        unsigned long long start, end;
        char type[64];

        if (sscanf(line, "PAT: [mem 0x%llx-0x%llx] %63s", &start, &end, type) != 3)
            continue;
        if (end <= lo || start >= hi)
            continue;
        seen++;
        if (strcmp(type, "write-combining") != 0) {
            printf("FAIL: PAT entry over BAR1 is not write-combining: %s", line);
            ok = 0;
        }
    }
    fclose(f);
    printf("pat: %d memtype entr%s over BAR1, %s\n", seen, seen == 1 ? "y" : "ies",
           ok ? "all write-combining" : "NOT all write-combining");
    return ok;
}

/* ---- kernel log ---- */

static const char *const kmsg_patterns[] = { "IO_PAGE_FAULT", "AER", "p2pdma", "DMAR", "conflicting memory types", NULL };

static int kmsg_open_at_end(void)
{
    int fd = open("/dev/kmsg", O_RDONLY | O_NONBLOCK | O_CLOEXEC);

    if (fd >= 0)
        lseek(fd, 0, SEEK_END);
    return fd;
}

/* New kernel log records matching a pattern since kmsg_open_at_end(); prints them. */
static int kmsg_new_matches(int fd)
{
    char rec[8192];
    int n = 0;

    if (fd < 0)
        return 0;
    for (;;) {
        ssize_t len = read(fd, rec, sizeof(rec) - 1);
        const char *msg;
        int i;

        if (len < 0) {
            if (errno == EPIPE)
                continue; /* overwritten records: keep reading */
            break;
        }
        rec[len] = '\0';
        msg = strchr(rec, ';');
        msg = msg ? msg + 1 : rec;
        for (i = 0; kmsg_patterns[i]; i++) {
            if (strstr(msg, kmsg_patterns[i])) {
                printf("kmsg: %s", msg);
                n++;
                break;
            }
        }
    }
    return n;
}

/* ---- parallel O_DIRECT reads ---- */

struct reader {
    struct dev *devs;
    int ndev;
    uint8_t *dst;
    unsigned long long dev_off, bytes, chunk;
    unsigned long long next; /* atomic chunk index */
    int err;                 /* first errno */
    unsigned long long err_at;
};

static void *reader_thread(void *arg)
{
    struct reader *r = arg;
    unsigned long long nchunks = r->bytes / r->chunk;

    for (;;) {
        unsigned long long i = __atomic_fetch_add(&r->next, 1, __ATOMIC_RELAXED), done = 0;
        struct dev *d;

        if (i >= nchunks || __atomic_load_n(&r->err, __ATOMIC_RELAXED))
            break;
        d = &r->devs[i % (unsigned long long)r->ndev];
        while (done < r->chunk) {
            ssize_t n = pread(d->fd, r->dst + i * r->chunk + done, r->chunk - done,
                              (off_t)(r->dev_off + i * r->chunk + done));
            if (n <= 0) {
                int e = n < 0 ? errno : EIO;
                int zero = 0;

                if (__atomic_compare_exchange_n(&r->err, &zero, e, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
                    r->err_at = i * r->chunk + done;
                return NULL;
            }
            done += (unsigned long long)n;
        }
    }
    return NULL;
}

/* Reads [dev_off, dev_off + bytes) into dst; returns seconds, or -1 with r->err set. */
static double parallel_read(struct reader *r, int qd)
{
    pthread_t th[64];
    double t0, t1;
    int i;

    r->next = 0;
    r->err = 0;
    t0 = now_s();
    for (i = 0; i < qd; i++)
        pthread_create(&th[i], NULL, reader_thread, r);
    for (i = 0; i < qd; i++)
        pthread_join(th[i], NULL);
    t1 = now_s();
    return r->err ? -1.0 : t1 - t0;
}

/* ---- checks ---- */

static uint64_t fnv_block(const uint64_t *w, unsigned long long n)
{
    uint64_t h = 0xcbf29ce484222325ull;
    unsigned long long i;

    for (i = 0; i < n; i++) {
        h ^= w[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

/* Every PFN of [map, map + len) inside [lo, hi); returns the first offending page index or -1 (-2: error). */
static long long pagemap_outside(const void *map, unsigned long long len, unsigned long long lo,
                                 unsigned long long hi, unsigned long long *pfn0)
{
    long page = sysconf(_SC_PAGESIZE);
    unsigned long long pages = len / (unsigned long long)page, i;
    uint64_t *ent = malloc(pages * sizeof(uint64_t));
    int fd = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
    off_t at = (off_t)((uintptr_t)map / (uintptr_t)page * sizeof(uint64_t));
    long long bad = -1;

    if (!ent || fd < 0 || pread(fd, ent, pages * sizeof(uint64_t), at) != (ssize_t)(pages * sizeof(uint64_t))) {
        free(ent);
        if (fd >= 0)
            close(fd);
        return -2;
    }
    close(fd);
    *pfn0 = ent[0] & ((1ull << 55) - 1);
    for (i = 0; i < pages; i++) {
        unsigned long long pfn = ent[i] & ((1ull << 55) - 1), phys = pfn * (unsigned long long)page;

        if (!(ent[i] >> 63) || pfn == 0 || phys < lo || phys >= hi) {
            bad = (long long)i;
            break;
        }
    }
    free(ent);
    return bad;
}

static int bar1_range(const char *bdf, unsigned long long *lo, unsigned long long *hi)
{
    char path[128], line[256];
    unsigned long long start, end, flags;
    FILE *f;
    int i;

    snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/resource", bdf);
    f = fopen(path, "r");
    if (!f)
        return -1;
    for (i = 0; i <= 1 && fgets(line, sizeof(line), f); i++)
        ;
    fclose(f);
    if (i != 2 || sscanf(line, "%llx %llx %llx", &start, &end, &flags) != 3 || !end)
        return -1;
    *lo = start;
    *hi = end + 1;
    return 0;
}

static void usage(void)
{
    printf("usage: vram_p2pmem_nvme_test --dev /dev/nvmeXnYpZ [--dev2 /dev/nvmeAnBpC] --offset BYTES --mib N\n"
           "                             [--qd 8] [--chunk-kib 1024] [--no-swiotlb-check] [libcuda path]\n");
}

struct vram {
    uint64_t handle;
    CUdeviceptr va;
    size_t size;
};

static int vram_alloc(struct vram *v, CUdevice dev, size_t bytes)
{
    CUmemAllocationProp prop = { .type = 1 /* PINNED */, .location = { 1 /* DEVICE */, dev } };
    CUmemAccessDesc acc = { .location = { 1, dev }, .flags = 3 /* PROT_READWRITE */ };
    size_t gran = 0;

    CK(p_cuMemGetAllocationGranularity(&gran, &prop, 1 /* RECOMMENDED */), EXIT_SETUP);
    if (gran < GRANULE)
        gran = GRANULE;
    v->size = (bytes + gran - 1) / gran * gran;
    CK(p_cuMemCreate(&v->handle, v->size, &prop, 0), EXIT_SETUP);
    CK(p_cuMemAddressReserve(&v->va, v->size, GRANULE, 0, 0), EXIT_SETUP);
    CK(p_cuMemMap(v->va, v->size, 0, v->handle, 0), EXIT_SETUP);
    CK(p_cuMemSetAccess(v->va, v->size, &acc, 1), EXIT_SETUP);
    return 0;
}

static int vram_free(struct vram *v)
{
    CK(p_cuMemUnmap(v->va, v->size), EXIT_VERIFY);
    CK(p_cuMemRelease(v->handle), EXIT_VERIFY);
    CK(p_cuMemAddressFree(v->va, v->size), EXIT_VERIFY);
    return 0;
}

/* dma-buf export + bind of `v`; returns the binding fd, or -1 with *err set (an export failure is printed). */
static int export_and_bind(const struct vram *v, int *dmabuf_fd, struct nv_rs_uvm_p2pmem_bind_params *bp,
                           int *err)
{
    uint32_t st = 0;
    int bfd;

    *dmabuf_fd = nv_rs_export_dmabuf(v->va, v->size, 0, &st);
    if (*dmabuf_fd < 0) {
        *err = errno;
        printf("NV_RS_UVM_EXPORT_DMABUF: %s (NV_STATUS 0x%x)\n", strerror(*err), st);
        return -1;
    }
    bfd = nv_rs_p2pmem_bind(*dmabuf_fd, bp);
    if (bfd < 0) {
        *err = errno;
        close(*dmabuf_fd);
        *dmabuf_fd = -1;
        return -1;
    }
    printf("bind: fd %d size 0x%llx registered 0x%llx added 0x%llx\n", bfd, (unsigned long long)bp->size,
           (unsigned long long)bp->registered_bytes, (unsigned long long)bp->added_bytes);
    return bfd;
}

int main(int argc, char **argv)
{
    const char *dev1 = NULL, *dev2 = NULL, *libpath = "libcuda.so.1";
    unsigned long long dev_off = ULLONG_MAX, mib = 0, chunk_kib = 1024, bytes, i;
    int qd = 8, ndev, a, rc, exit_code = 0, verify_fail = 0, fallback = 0, no_swiotlb_check = 0, berr = 0;
    int swiotlb_result, pat_result;
    struct swiotlb_probe swiotlb;
    struct dev devs[2];
    struct vram v, v2;
    struct nv_rs_uvm_p2pmem_bind_params bp, bp2;
    struct reader r;
    char bdf[32], path[PATH_MAX];
    long long cap_mb, resident;
    unsigned long long bar_lo, bar_hi, pfn0 = 0;
    int dmabuf_fd, bind_fd, dmabuf2 = -1, bind2 = -1, kmsg, kmsg_hits;
    uint8_t *map, *cpu, *host;
    uint64_t *gpu_sums, *cpu_sums;
    unsigned long long nblocks, canary_left = 0, mismatch_at = ULLONG_MAX;
    double t_p2p, t_bounce, t0;
    CUdevice cudev;
    CUcontext ctx;
    CUmodule mod;
    CUfunction fnv;
    CUdeviceptr d_sums;
    void *lib, *pinned = NULL;

    signal(SIGALRM, on_alarm);
    alarm(WATCHDOG_SECS);
    for (a = 1; a < argc; a++) {
        if (!strcmp(argv[a], "--dev") && a + 1 < argc)
            dev1 = argv[++a];
        else if (!strcmp(argv[a], "--dev2") && a + 1 < argc)
            dev2 = argv[++a];
        else if (!strcmp(argv[a], "--offset") && a + 1 < argc)
            dev_off = strtoull(argv[++a], NULL, 0);
        else if (!strcmp(argv[a], "--mib") && a + 1 < argc)
            mib = strtoull(argv[++a], NULL, 0);
        else if (!strcmp(argv[a], "--qd") && a + 1 < argc)
            qd = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--chunk-kib") && a + 1 < argc)
            chunk_kib = strtoull(argv[++a], NULL, 0);
        else if (!strcmp(argv[a], "--no-swiotlb-check"))
            no_swiotlb_check = 1;
        else if (argv[a][0] != '-')
            libpath = argv[a];
        else {
            usage();
            return EXIT_SETUP;
        }
    }
    if (!dev1 || dev_off == ULLONG_MAX || mib == 0 || mib % 2 || qd < 1 || qd > 64 || chunk_kib < 4 ||
        chunk_kib % 4 || (mib << 10) % chunk_kib || dev_off % 4096) {
        usage();
        printf("SETUP: --mib must be even, --offset 4 KiB aligned, --chunk-kib a 4 KiB multiple dividing --mib, --qd 1..64\n");
        return EXIT_SETUP;
    }
    bytes = mib << 20;

    /* 1. preflight */
    if (geteuid() != 0) {
        printf("SETUP: run as root (CAP_SYS_ADMIN for the bind, PFNs in /proc/self/pagemap, /dev/kmsg)\n");
        return EXIT_SETUP;
    }
    cap_mb = read_ll("/sys/module/nvidia_rs/parameters/p2pmem_max_mb");
    printf("p2pmem_max_mb: %lld\n", cap_mb);
    if (cap_mb <= 0) {
        printf("SETUP: load nvidia_rs with p2pmem_max_mb=<MiB> (0 = off)\n");
        return EXIT_SETUP;
    }
    if ((unsigned long long)cap_mb < mib) {
        printf("SETUP: --mib %llu exceeds p2pmem_max_mb %lld\n", mib, cap_mb);
        return EXIT_SETUP;
    }
    /* registered runs stay until the driver unbinds: earlier runs (of this tool or others) use up the cap */
    if ((unsigned long long)cap_mb < 2 * mib)
        printf("note: p2pmem_max_mb %lld < 2 x --mib: the step-10 rebind will likely be skipped (ENOSPC)\n",
               cap_mb);
    if (read_ll(SWIOTLB_DIR "/io_tlb_nslabs") < 0 && !no_swiotlb_check) {
        printf("SETUP: %s is unreadable, so a swiotlb bounce could not be ruled out; mount debugfs, or pass "
               "--no-swiotlb-check to run with the p2p line marked unverified\n",
               SWIOTLB_DIR);
        return EXIT_SETUP;
    }
    ndev = dev2 ? 2 : 1;
    if (dev_open(&devs[0], dev1) || (dev2 && dev_open(&devs[1], dev2)))
        return EXIT_SETUP;
    for (a = 0; a < ndev; a++) {
        if (dev_off + bytes > devs[a].size) {
            printf("SETUP: %s is 0x%llx bytes; [0x%llx, +0x%llx) does not fit\n", devs[a].path, devs[a].size, dev_off,
                   bytes);
            return EXIT_SETUP;
        }
        printf("dev%d: %s (%s)\n", a, devs[a].path, devs[a].sysfs);
        if (devs[a].pci[0]) {
            print_link("nvme", devs[a].pci);
            snprintf(path, sizeof(path), "%s", devs[a].pci);
            *strrchr(path, '/') = '\0';
            if (is_bdf(strrchr(path, '/') + 1))
                print_link("nvme root/bridge port", path);
        }
    }

    lib = dlopen(libpath, RTLD_NOW);
    if (!lib) {
        printf("SETUP: dlopen %s: %s\n", libpath, dlerror());
        return EXIT_SETUP;
    }
    LOAD(lib, cuInit); LOAD(lib, cuDeviceGet); LOAD(lib, cuDeviceGetPCIBusId); LOAD(lib, cuCtxCreate_v2);
    LOAD(lib, cuCtxSynchronize); LOAD(lib, cuCtxDestroy_v2); LOAD(lib, cuMemAlloc_v2); LOAD(lib, cuMemFree_v2);
    LOAD(lib, cuMemHostAlloc); LOAD(lib, cuMemFreeHost); LOAD(lib, cuMemcpyHtoD_v2); LOAD(lib, cuMemcpyDtoH_v2);
    LOAD(lib, cuMemsetD32_v2); LOAD(lib, cuMemGetInfo_v2); LOAD(lib, cuMemGetAllocationGranularity); LOAD(lib, cuMemCreate);
    LOAD(lib, cuMemAddressReserve); LOAD(lib, cuMemMap); LOAD(lib, cuMemSetAccess); LOAD(lib, cuMemUnmap);
    LOAD(lib, cuMemRelease); LOAD(lib, cuMemAddressFree); LOAD(lib, cuModuleLoadData);
    LOAD(lib, cuModuleGetFunction); LOAD(lib, cuModuleUnload); LOAD(lib, cuLaunchKernel);

    CK(p_cuInit(0), EXIT_SETUP);
    CK(p_cuDeviceGet(&cudev, 0), EXIT_SETUP);
    CK(p_cuCtxCreate_v2(&ctx, 0, cudev), EXIT_SETUP);
    CK(p_cuDeviceGetPCIBusId(bdf, sizeof(bdf), cudev), EXIT_SETUP);
    for (i = 0; bdf[i]; i++)
        bdf[i] = (char)tolower((unsigned char)bdf[i]);
    snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s", bdf);
    {
        char real[PATH_MAX];

        if (realpath(path, real)) {
            print_link("gpu", real);
            *strrchr(real, '/') = '\0';
            if (is_bdf(strrchr(real, '/') + 1))
                print_link("gpu root/bridge port", real);
        }
    }
    if (bar1_range(bdf, &bar_lo, &bar_hi)) {
        printf("SETUP: cannot read BAR1 of %s\n", bdf);
        return EXIT_SETUP;
    }
    printf("gpu: %s BAR1 [0x%llx, 0x%llx)\n", bdf, bar_lo, bar_hi);

    /* 2. allocate, export, bind, map */
    if ((rc = vram_alloc(&v, cudev, bytes)))
        return rc;
    printf("cuMemCreate: va 0x%llx size 0x%zx\n", (unsigned long long)v.va, v.size);
    bind_fd = export_and_bind(&v, &dmabuf_fd, &bp, &berr);
    if (bind_fd < 0) {
        printf("SETUP: NV_RS_UVM_P2PMEM_BIND: %s%s\n", strerror(berr),
               berr == ENOSPC ? " (p2pmem_max_mb is cumulative over the module's lifetime: earlier binds' runs "
                                "count; raise it or reload the driver)"
                              : "");
        return EXIT_SETUP;
    }
    map = mmap(NULL, v.size, PROT_READ | PROT_WRITE, MAP_SHARED, bind_fd, 0);
    if (map == MAP_FAILED) {
        printf("SETUP: mmap binding: %s\n", strerror(errno));
        return EXIT_SETUP;
    }

    /* 3. alias */
    {
        long long bad = pagemap_outside(map, v.size, bar_lo, bar_hi, &pfn0);

        if (bad != -1) {
            printf("FAIL: mapping page %lld is not in BAR1 (%s)\n", bad, bad == -2 ? "pagemap unreadable" : "PFN outside");
            return EXIT_VERIFY;
        }
        printf("PASS: all %zu pages in BAR1 (first at BAR1 + 0x%llx)\n", v.size / 4096, pfn0 * 4096 - bar_lo);
    }
    host = aligned_alloc(4096, v.size);
    cpu = aligned_alloc(4096, bytes);
    if (!host || !cpu) {
        printf("SETUP: out of host memory\n");
        return EXIT_SETUP;
    }
    memset(host, 0, v.size);
    for (i = 0; i < v.size / 4096; i++)
        ((uint64_t *)host)[i * 512] = i ^ TAG_MAGIC;
    CK(p_cuMemcpyHtoD_v2(v.va, host, v.size), EXIT_VERIFY);
    CK(p_cuCtxSynchronize(), EXIT_VERIFY);
    for (i = 0; i < v.size / 4096; i++) {
        uint64_t got = *(volatile uint64_t *)(map + i * 4096);

        if (got != (i ^ TAG_MAGIC)) {
            printf("FAIL: tag of page %llu reads 0x%llx through the binding, want 0x%llx\n", i,
                   (unsigned long long)got, (unsigned long long)(i ^ TAG_MAGIC));
            return EXIT_VERIFY;
        }
    }
    printf("PASS: per-page tags written by CUDA read back in order through the binding\n");

    /* 4. canary */
    CK(p_cuMemsetD32_v2(v.va, CANARY, v.size / 4), EXIT_VERIFY);
    CK(p_cuCtxSynchronize(), EXIT_VERIFY);

    /* 5. baselines */
    for (a = 0; a < ndev; a++) {
        posix_fadvise(devs[a].buffered_fd, (off_t)dev_off, (off_t)bytes, POSIX_FADV_DONTNEED);
        devs[a].sectors_before = dev_sectors_read(&devs[a]);
        devs[a].expect_bytes = 0;
    }
    for (i = 0; i < bytes / (chunk_kib << 10); i++)
        devs[i % (unsigned long long)ndev].expect_bytes += chunk_kib << 10;
    kmsg = kmsg_open_at_end();
    swiotlb_arm(&swiotlb);

    /* 6. timed P2P read */
    memset(&r, 0, sizeof(r));
    r.devs = devs;
    r.ndev = ndev;
    r.dst = map;
    r.dev_off = dev_off;
    r.bytes = bytes;
    r.chunk = chunk_kib << 10;
    t_p2p = parallel_read(&r, qd);
    if (t_p2p < 0) {
        printf("bytes: %llu\n", bytes);
        printf("p2p: NO - O_DIRECT into the binding failed at +0x%llx: %s%s\n", r.err_at, strerror(r.err),
               r.err == EREMOTEIO ? " (the NVMe queue or pci_p2pdma_distance refused P2PDMA)" : "");
        kmsg_new_matches(kmsg);
        printf("RESULT: FAIL (no P2P)\n");
        return EXIT_FALLBACK;
    }

    /* 7. post-checks */
    swiotlb_result = swiotlb_bounced(&swiotlb);
    for (a = 0; a < ndev; a++) {
        long long delta = dev_sectors_read(&devs[a]) - devs[a].sectors_before;
        long long want = (long long)(devs[a].expect_bytes / 512);

        resident = dev_resident_pages(&devs[a], dev_off, bytes);
        printf("dev%d: sectors read +%lld (this test %lld%s), page-cache pages of the range %lld\n", a, delta, want,
               delta > want ? "; the rest is other I/O on the device" : "", resident);
        if (delta < want) {
            printf("FAIL: dev%d read fewer sectors than the test asked for: not all reads reached the NVMe\n", a);
            fallback = 1;
        }
        if (resident != 0) {
            printf("FAIL: dev%d has %lld page-cache pages of the range: a buffered path ran\n", a, resident);
            fallback = 1;
        }
    }
    if (swiotlb_result > 0) {
        printf("FAIL: a swiotlb slot was allocated during the read: possible bounce\n");
        fallback = 1;
    }
    pat_result = pat_bar1_all_wc(bar_lo, bar_hi);
    if (pat_result < 0)
        printf("pat: unverified (%s unreadable)\n", PAT_LIST);
    verify_fail |= pat_result == 0;
    kmsg_hits = kmsg_new_matches(kmsg);
    if (kmsg_hits) {
        printf("FAIL: %d new IOMMU/AER/p2pdma/PAT kernel log line(s)\n", kmsg_hits);
        verify_fail = 1;
    }

    /* 8. verify: GPU checksum, DtoH and CPU read must agree */
    r.dst = cpu;
    if (parallel_read(&r, qd) < 0) {
        printf("FAIL: CPU O_DIRECT reference read: %s\n", strerror(r.err));
        return EXIT_SETUP;
    }
    nblocks = bytes / (FNV_WORDS_PER_BLOCK * 8);
    gpu_sums = calloc(nblocks, sizeof(uint64_t));
    cpu_sums = calloc(nblocks, sizeof(uint64_t));
    if (!gpu_sums || !cpu_sums)
        return EXIT_SETUP;
    CK(p_cuModuleLoadData(&mod, fnv_ptx), EXIT_SETUP);
    CK(p_cuModuleGetFunction(&fnv, mod, "fnv"), EXIT_SETUP);
    CK(p_cuMemAlloc_v2(&d_sums, nblocks * sizeof(uint64_t)), EXIT_SETUP);
    {
        CUdeviceptr src = v.va;
        unsigned long long words = FNV_WORDS_PER_BLOCK;
        void *params[] = { &src, &d_sums, &words };

        CK(p_cuLaunchKernel(fnv, (unsigned)nblocks, 1, 1, 1, 1, 1, 0, NULL, params, NULL), EXIT_VERIFY);
        CK(p_cuCtxSynchronize(), EXIT_VERIFY);
        CK(p_cuMemcpyDtoH_v2(gpu_sums, d_sums, nblocks * sizeof(uint64_t)), EXIT_VERIFY);
    }
    for (i = 0; i < nblocks; i++)
        cpu_sums[i] = fnv_block((const uint64_t *)cpu + i * FNV_WORDS_PER_BLOCK, FNV_WORDS_PER_BLOCK);
    {
        unsigned long long bad = 0;

        for (i = 0; i < nblocks; i++)
            bad += gpu_sums[i] != cpu_sums[i];
        printf("checksum_match: %s (%llu of %llu 256 KiB blocks differ)\n", bad ? "no" : "yes", bad, nblocks);
        verify_fail |= bad != 0;
    }
    memset(host, 0xa5, v.size); /* poison */
    CK(p_cuMemcpyDtoH_v2(host, v.va, bytes), EXIT_VERIFY);
    for (i = 0; i < bytes; i++) {
        if (host[i] != cpu[i]) {
            mismatch_at = i;
            break;
        }
    }
    for (i = 0; i < bytes / 4; i++)
        canary_left += ((uint32_t *)host)[i] == CANARY && ((uint32_t *)cpu)[i] != CANARY;
    printf("dtoh_match: %s", mismatch_at == ULLONG_MAX ? "yes\n" : "no");
    if (mismatch_at != ULLONG_MAX)
        printf(" (first difference at +0x%llx: VRAM %02x, disk %02x)\n", mismatch_at, host[mismatch_at],
               cpu[mismatch_at]);
    printf("canary words left where the disk has other data: %llu\n", canary_left);
    verify_fail |= mismatch_at != ULLONG_MAX || canary_left != 0;

    /* 9. bounce baseline: O_DIRECT into pinned host memory, then HtoD */
    CK(p_cuMemHostAlloc(&pinned, bytes, 0), EXIT_SETUP);
    r.dst = pinned;
    t0 = now_s();
    if (parallel_read(&r, qd) < 0) {
        printf("FAIL: bounce read: %s\n", strerror(r.err));
        return EXIT_SETUP;
    }
    CK(p_cuMemcpyHtoD_v2(v.va, pinned, bytes), EXIT_VERIFY);
    CK(p_cuCtxSynchronize(), EXIT_VERIFY);
    t_bounce = now_s() - t0;

    /* 10. lifetime: the binding keeps the VRAM after the CUDA free, even when CUDA reuses freed VRAM */
    if ((rc = vram_free(&v)))
        return rc;
    CK(p_cuCtxSynchronize(), EXIT_VERIFY);
    {
        size_t free_b = 0, total_b = 0, want;
        unsigned long long bad = 0, filler_hits = 0;
        struct vram f = { 0 };
        int filled = 0;

        CK(p_cuMemGetInfo_v2(&free_b, &total_b), EXIT_SETUP);
        /* had the pin failed, the freed frames are back with the allocator: take as many as possible */
        want = free_b > (256u << 20) ? free_b - (256u << 20) : 0; /* headroom for the context */
        if (want > 2 * v.size)
            want = 2 * v.size;
        want &= ~(size_t)(GRANULE - 1);
        if (want >= v.size) {
            if ((rc = vram_alloc(&f, cudev, want)))
                return rc;
            CK(p_cuMemsetD32_v2(f.va, FILLER, f.size / 4), EXIT_VERIFY);
            CK(p_cuCtxSynchronize(), EXIT_VERIFY);
            filled = 1;
            printf("lifetime: filled 0x%zx bytes of fresh VRAM with 0x%08x\n", f.size, FILLER);
        } else {
            printf("lifetime: only 0x%zx bytes of VRAM free, no filler: a failed pin may go unseen\n", free_b);
        }
        for (i = 0; i < bytes / 4096; i++) {
            uint64_t got = *(volatile uint64_t *)(map + i * 4096), disk = *(const uint64_t *)(cpu + i * 4096);

            bad += got != disk;
            filler_hits += got == ((uint64_t)FILLER << 32 | FILLER) && disk != got;
        }
        printf("lifetime: after cuMemRelease %llu of %llu pages differ from the disk (%llu hold the filler)%s\n",
               bad, bytes / 4096, filler_hits, bad ? ": the pin did NOT hold" : "");
        verify_fail |= bad != 0;
        if (filled && (rc = vram_free(&f)))
            return rc;
    }
    munmap(map, v.size);
    close(bind_fd);
    close(dmabuf_fd);
    /* information only: the earlier binding's release and unpin are asynchronous, so this usually lands
     * on other frames and needs new runs, which the cumulative cap may refuse */
    if ((rc = vram_alloc(&v2, cudev, bytes)))
        return rc;
    bind2 = export_and_bind(&v2, &dmabuf2, &bp2, &berr);
    if (bind2 < 0) {
        printf("rebind: SKIP (%s%s)\n", strerror(berr),
               berr == ENOSPC ? ": p2pmem_max_mb is used up by registered runs" : "");
    } else {
        printf("rebind: bound again (added 0x%llx bytes, registered 0x%llx)\n",
               (unsigned long long)bp2.added_bytes, (unsigned long long)bp2.registered_bytes);
        close(bind2);
        close(dmabuf2);
    }
    vram_free(&v2);

    printf("bytes: %llu\n", bytes);
    printf("p2p_read: %.2f GB/s (%d thread(s), %llu KiB chunks, %d device(s))\n", (double)bytes / t_p2p / 1e9, qd,
           chunk_kib, ndev);
    printf("bounce_read: %.2f GB/s (O_DIRECT into pinned host memory + cuMemcpyHtoD)\n",
           (double)bytes / t_bounce / 1e9);
    if (t_p2p > 2 * t_bounce)
        printf("WARN: p2p_read is under half of bounce_read: a CPU copy, a slow link or a shallow queue (--qd)\n");
    if (fallback)
        printf("p2p: NO (a fallback path was detected, see FAIL lines)\n");
    else
        printf("p2p: yes (O_DIRECT into the binding succeeded, the NVMe read the sectors, no page cache, %s)\n",
               swiotlb_result < 0 ? "swiotlb bounce UNVERIFIED" : "no swiotlb bounce");
    p_cuMemFreeHost(pinned);
    p_cuMemFree_v2(d_sums);
    p_cuModuleUnload(mod);
    p_cuCtxDestroy_v2(ctx);
    if (verify_fail)
        exit_code = EXIT_VERIFY;
    else if (fallback)
        exit_code = EXIT_FALLBACK;
    printf("RESULT: %s\n", exit_code == 0 ? "PASS" : exit_code == EXIT_VERIFY ? "FAIL (verify)" : "FAIL (fallback)");
    return exit_code;
}
