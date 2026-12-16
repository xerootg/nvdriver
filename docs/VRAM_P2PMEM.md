# VRAM as PCI P2PDMA memory (NVMe -> VRAM, CUDA-visible)

Status: implemented (`kernel-open/nvidia/p2pmem.c`, `src/nvidia/src/gpu/p2pmem.rs`), offline gates only; not yet run on hardware. Opt-in, default off. This is an nvidia_rs extension with no stock-580
counterpart (like `NV_RS_UVM_EXPORT_DMABUF`); it changes no RM control or UVM behaviour.

## Goal

1. An NVMe drive DMAs file data straight into GPU VRAM through the kernel's PCI P2PDMA support, on Linux 6.8
   (no NVMe or io_uring dma-buf importer exists there).
2. A CUDA kernel in the same process reads those bytes from its own allocation, with no copy and no bounce
   through system RAM.

The ceiling is the GPU's PCIe link. The point is removing the host bounce, not exceeding the link.

## Chosen approach: bind a CUDA allocation's dma-buf to ZONE_DEVICE pages

On 6.8 the only way an NVMe controller DMAs into device memory from userspace is `O_DIRECT` I/O into a user
mapping of P2PDMA `struct page`s (`FOLL_PCI_P2PDMA`, 6.2+). Those pages come from `pci_p2pdma_add_resource()`
over a BAR range. On GA10x/Ada, nvidia_rs maps all VRAM 1:1 through BAR1 (`Ga10xMem::bar1_identity`), so BAR1
offset == FB offset and a P2PDMA page over BAR1 offset X *is* FB byte X.

Flow:

1. The process allocates VRAM with CUDA (`cuMemCreate` + `cuMemMap`, 2 MiB granularity).
2. It exports that range as a dma-buf with the existing `NV_RS_UVM_EXPORT_DMABUF` (resolve, ownership check,
   pin; the pin keeps the frames even after `cuMemFree`).
3. It passes the dma-buf fd to a new ioctl, `NV_RS_UVM_P2PMEM_BIND`. The kernel checks the dma-buf is
   nvidia_rs's own, makes sure every FB range it covers has P2PDMA pages (registering the missing runs with
   `pci_p2pdma_add_resource`, within a cap), and returns a **binding fd**.
4. `mmap(MAP_SHARED)` of the binding fd inserts the P2PDMA pages, in dma-buf offset order, into the process.
5. `pread(O_DIRECT)` from a raw NVMe block device into that mapping DMAs into the CUDA allocation's VRAM.
   After the read completes, a CUDA kernel or `cuMemcpyDtoH` on the CUDA pointer sees the data.

The kernel keeps every registered run's pages allocated out of the p2pdma gen_pool for the whole binding
of the driver. Userspace never gets them through `/sys/bus/pci/devices/<gpu>/p2pmem/allocate` (that file's
pool is always empty). It only gets them through a binding, and only while the binding holds the dma-buf,
which holds the pin. So a P2PDMA page can only be mapped while its FB frames belong to the bound
allocation. That is the central safety rule.

Registered runs are never removed (6.8 has no removal API; they live until unbind), so they are **reused**:
a later binding whose extents fall inside already-registered runs takes their existing pages. Only
uncovered parts are added. Total registered bytes are capped by the module parameter.

### Rejected alternatives

- **Fixed carve-out at boot, published as p2pmem:** CUDA cannot place an allocation at a chosen FB offset, so
  CUDA could not see the bytes without new RM placement or forged OPAQUE_FD imports.
- **Plain sysfs `p2pmem/allocate` over a CUDA allocation's range:** the gen_pool hands any page to any root
  mmap, and pages return to the pool on munmap, so VRAM reused by CUDA could alias a later NVMe write.
- **NVMe or io_uring as a dma-buf importer:** neither exists on 6.8.
- **CUDA importing a dma-buf (`cuImportExternalMemory`):** Linux CUDA takes only OPAQUE_FD, not a dma-buf.
- **Extending `nvidia_rs_peermem` / `nv_rs_p2p_get_pages`:** no pin, no ownership, no struct pages; the block
  layer cannot use it.
- **`cudaHostRegister(IOMEMORY)` on a BAR1 mapping:** that is host-mapped I/O memory, not the allocation CUDA
  kernels use.
- **io_uring fixed buffers:** `FOLL_LONGTERM` together with `FOLL_PCI_P2PDMA` is refused by GUP on 6.8.
  Non-fixed io_uring, libaio and threaded `pread` all work.

## Kernel API (Linux 6.8, `include/linux/pci-p2pdma.h`, `anon_inodes.h`, `mm.h`)

All are exported on the target kernel (`EXPORT_SYMBOL_GPL` is fine: the module is "Dual MIT/GPL").

```c
int pci_p2pdma_add_resource(struct pci_dev *pdev, int bar, size_t size, u64 offset);
void *pci_alloc_p2pmem(struct pci_dev *pdev, size_t size);
void pci_free_p2pmem(struct pci_dev *pdev, void *addr, size_t size);
pci_bus_addr_t pci_p2pmem_virt_to_bus(struct pci_dev *pdev, void *addr);
struct file *anon_inode_create_getfile(const char *name, const struct file_operations *fops,
                                       void *priv, int flags, const struct inode *context_inode);
int vm_insert_page(struct vm_area_struct *vma, unsigned long addr, struct page *page);
void unmap_mapping_range(struct address_space *mapping, loff_t const holebegin,
                         loff_t const holelen, int even_cows);
void __iomem *ioremap_wc(resource_size_t offset, unsigned long size);
```

Usage rules:

- `bar` is the Linux resource index `nv_rs_pci_bar_index(pdev, 1)`. `offset` is the FB offset (== BAR1
  offset), and `size` is the run length. Both must be 2 MiB aligned (x86-64 `SPARSEMEM_VMEMMAP` subsection).
  The run must end at or before `bar1_mapped`. Adjacent runs are allowed: the 6.8 conflict check in
  `pagemap_range()` is per pfn.
- **Memory type.** Around each `pci_p2pdma_add_resource`, hold a transient `ioremap_wc()` of exactly the run.
  `memremap_pages()` reserves PAT with `strict=0` and then inherits WC instead of UC-. nvidia_rs's later
  `nv_rs_pci_bar1_zero` WC mappings over those frames (when CUDA reuses them) then stay WC and do not get
  downgraded to UC-. Unmap it after add_resource returns: the pgmap keeps its own WC memtype entry.
- **Draining the pool.** Immediately after a successful add, under the per-GPU p2pmem mutex, call
  `pci_alloc_p2pmem(pdev, run_len)`. Check it with `pci_p2pmem_virt_to_bus(pdev, virt) ==
  pci_bus_address(pdev, bar) + offset`. Every earlier run is already fully allocated, so the only free chunk
  is the new run, and gen_pool returns it whole. If the check fails or the allocation returns NULL (a root
  process raced on `p2pmem/allocate`), free whatever was returned. Then mark the run **poisoned**: keep that
  binding's dma-buf reference forever, so the frames are never handed back to CUDA, and fail the bind with
  `-EBUSY`. Never call `pci_p2pmem_publish()`.
- **Page for FB offset x** = `pfn_to_page(PHYS_PFN(bar1_start + x))` (the same page as `virt_to_page(run->virt + (x - run->offset))`). The pages are at rest at
  refcount 1. `vm_insert_page` raises it to 2 and munmap drops it back to 1. Unlike `p2pmem_alloc_mmap`, the
  binding does **not** `put_page` after inserting, so the refcount never reaches 0, and
  `p2pdma_page_free` never returns a page to the pool behind our back.
- **Idle test.** A run's page is idle when `page_ref_count(page) == 1`. A user mapping or an in-flight
  O_DIRECT GUP pin (`FOLL_PIN` adds `GUP_PIN_COUNTING_BIAS`) both raise it.
- **Binding file.** Create it with `anon_inode_create_getfile("[nvidia_rs_p2pmem]", &fops, binding,
  O_RDWR | O_CLOEXEC, NULL)`. That makes a fresh inode, so `file->f_mapping` is private to the binding and
  `unmap_mapping_range(file->f_mapping, 0, 0, 1)` zaps exactly its user PTEs. The plain `anon_inode_getfile`
  shares one inode across all files.

## Lifetime and teardown

Objects, per GPU (`struct nv_rs_p2pmem_gpu`, hung off the pdev's owner state, under one mutex):

- `runs[]`: `{fb_offset, len, virt, poisoned}`. Each is created by add_resource and then allocated out.
  Runs only grow. Their sum is at most `p2pmem_max_mb`.
- `bindings`: each one holds one `struct dma_buf *` reference (`get_dma_buf`), the extent list copied from
  the dma-buf, the binding `file`, and `revoked` and `mapped` state.

Rules:

1. **Bind** refuses the request when any of these holds: `p2pmem_max_mb == 0` (`-EOPNOTSUPP`); the caller
   lacks `CAP_SYS_ADMIN` (`-EPERM`); the GPU is being removed or `bar1_mapped` does not cover the range
   (`-ENODEV`); the dma-buf's ops are not `nv_rs_dmabuf_ops`, it is the raw BAR1 export (no pins), it is
   revoked, or it is not fully filled (`-EINVAL`); any extent is not 2 MiB aligned in offset and size
   (`-EINVAL`); any pinned backing has a compressible PTE kind (`-EINVAL`, because the BAR1 identity PTEs
   are kind 0 and would DMA raw compressed bytes); the cap would be exceeded (`-ENOSPC`).
2. **Mmap** must be `VM_MAYSHARE`, page aligned, with `vm_pgoff*PAGE_SIZE + len <= size`. It sets
   `VM_DONTCOPY | VM_DONTEXPAND | VM_DONTDUMP` and inserts every page up front (no fault handler), so
   `vm_ops->may_split` refuses splits. It returns `-ENODEV` once the binding is revoked.
3. **Binding release** (last fput, which is after the last munmap, since a vma holds its file) must not
   drop the dma-buf reference while any page of its extents is busy. An async O_DIRECT can still hold GUP
   pins after munmap. Check idleness. If something is busy, re-check from a delayed work item every 100 ms
   and log every 10 s. Only `dma_buf_put` when idle, so the pin outlives every DMA into those frames. The
   runs stay registered.
4. **GPU removal** (`nv_rs_rmapi_node_gpu_remove_dev`), **before** `nv_rs_dmabuf_revoke_pdev`:
   `nv_rs_p2pmem_revoke_pdev(pdev)` refuses new binds, then for each binding sets `revoked` and calls
   `unmap_mapping_range(f_mapping, 0, 0, 1)`. It waits uninterruptibly but with a logged, bounded poll
   until every run page is idle, then `dma_buf_put`s each binding's reference. After that it calls
   `pci_free_p2pmem` on every non-poisoned run. Poisoned runs are freed here too, because the GPU is going
   away anyway. This must happen before GSP/BAR1 teardown and before devres runs `memunmap_pages`, which
   waits on the pgmap's percpu ref that `pci_alloc_p2pmem` holds. Known window: between `pci_free_p2pmem`
   and devres removing `p2pmem/allocate`, a root process could mmap pages of a dying BAR1. That window is
   root-only and only during unbind, and it is the same as stock p2pdma behaviour.
5. **Suspend/resume and GSP recovery:** binds are refused unless `bar1_mapped` covers the range. Mappings
   are not revoked over suspend, because BAR1 identity is rebuilt identically by `boot_rm`. I/O issued
   during the gap is unsupported.
6. **Coherence:** the guarantee covers only completion-then-launch. The NVMe write is complete when the
   read syscall returns. Launch CUDA work after that. A kernel already running and polling the buffer is
   out of contract.

## User-facing interface

- **Module parameter** (in `kernel-open/nvidia/p2pmem.c`): `static uint p2pmem_max_mb;`
  `module_param(p2pmem_max_mb, uint, 0444);`
  `MODULE_PARM_DESC(p2pmem_max_mb, "Max VRAM per GPU registered as PCI P2PDMA pages for NVMe->VRAM binds,
  MiB, 2 MiB multiple (default: 0 = off)")`. With 0 nothing new runs: no add_resource, no sysfs `p2pmem`
  directory, and the ioctl returns `-EOPNOTSUPP`. The struct page cost is about 16 MiB of host RAM per GiB.
- **Ioctl** on the process's `/dev/nvidia-uvm` fd (integrated UVM only; with `uvm_bridge` it is absent and
  returns `ENOTTY`), next to `NV_RS_UVM_EXPORT_DMABUF`:

  ```c
  #define NV_RS_UVM_P2PMEM_BIND 0x4e520002u
  struct nv_rs_uvm_p2pmem_bind_params {
      s32 dmabuf_fd;        /* IN: an nvidia_rs dma-buf (NV_RS_UVM_EXPORT_DMABUF or NV_ESC_EXPORT_TO_DMABUF_FD) */
      u32 flags;            /* IN: 0 */
      s32 fd;               /* OUT: binding fd (O_CLOEXEC); mmap MAP_SHARED */
      u32 reserved;         /* 0 */
      u64 size;             /* OUT: bytes, == dma-buf size */
      u64 registered_bytes; /* OUT: P2PDMA bytes registered on this GPU after the call */
      u64 added_bytes;      /* OUT: bytes newly registered by this call (0 = all reused) */
  };
  ```

  The return value is 0 or `-errno`. The fd is installed only after the reply is copied back (the
  `nv_rs_dmabuf_pending` pattern).
- **sysfs, read-only:** the kernel's own `/sys/bus/pci/devices/<gpu>/p2pmem/{size,available,published}`
  appear after the first bind. `available` stays 0 and `published` stays 0. nvidia_rs adds nothing else.
- **dmesg:** the kernel's `added peer-to-peer DMA memory ...` line for each run, plus one nvidia_rs line per
  bind (offset, size, added or reused).

## Test plan

Offline, before any hardware: `make modules` and the module gate, `make check`, `make test`,
`tools/validate_all.sh`. Add a cargo unit test for the pin eligibility predicate (compressible kind
refused, plain kind accepted). Add a host test for the run-coverage arithmetic: reuse, split, cap and
alignment, as a pure Rust function in `nv_rs_core`.

Hardware tool `tools/vram_p2pmem_nvme_test.c` (C, `dlopen("libcuda.so.1")`, embedded PTX through
`cuModuleLoadData`, no CUDA headers, built like `tools/cuda_dmabuf_uvm_export_test.c`; 120 s watchdog;
must run as root):

```
vram_p2pmem_nvme_test --dev /dev/nvmeXnYpZ [--dev2 /dev/nvmeAnBpC] --offset BYTES --mib N
                      [--qd 8] [--chunk-kib 1024] [libcuda path]
```

1. **Preflight.** `p2pmem_max_mb > 0`. Every `--dev` is a block device whose parent is an `nvme*n*`
   disk: md, dm and loop are refused, because md never sets `QUEUE_FLAG_PCI_P2PDMA` and fails with
   `EREMOTEIO`. Devices are opened `O_RDONLY | O_DIRECT` only, and `fcntl(F_GETFL)` must show `O_DIRECT`.
   Print the NVMe and GPU root port `LnkSta`.
2. **Allocate and bind.** `cuMemCreate` with N MiB rounded up to the granularity (2 MiB), then `cuMemMap`
   and `cuMemSetAccess`. Export with `NV_RS_UVM_EXPORT_DMABUF` (flags 0). Bind, and `mmap` the binding fd
   `MAP_SHARED`.
3. **Prove the alias.** Read `/proc/self/pagemap` for every mapped page. Each PFN must lie inside the
   GPU's BAR1 resource (from `/sys/bus/pci/devices/<gpu>/resource`). Then `cuMemcpyHtoD` a tag into the
   first 8 bytes of each 4 KiB page (`page_index ^ magic`). The CPU reads the tags back through the
   binding mapping (volatile loads), which checks both the alias and the page order.
4. **Canary.** `cuMemsetD32` the whole buffer to `0xDEADBEEF`, then `cuCtxSynchronize`.
5. **Baselines.** `posix_fadvise(DONTNEED)` the range on a separate buffered `O_RDONLY` fd. Snapshot:
   - `/sys/block/<disk>/stat` sectors read;
   - `/sys/kernel/debug/swiotlb/io_tlb_used`, if present;
   - the count of `IO_PAGE_FAULT`, `AER` and `p2pdma` lines in `/dev/kmsg`.
6. **Timed P2P read.** `--qd` threads do `pread(O_DIRECT)` of `--chunk-kib` pieces into the binding
   mapping, split across `--dev`/`--dev2` (RAID1 members hold the same bytes at the same offset). Time
   from the first submit to the last completion, and report GB/s.
7. **Post-checks.** The sectors delta must equal exactly N MiB / 512 per device, which proves the NVMe did
   the reads. `mincore()` over an mmap of the buffered fd range must show 0 resident pages, which proves
   no buffered path ran. The swiotlb `io_tlb_used` delta must be 0. There must be no new IOMMU fault, AER
   or p2pdma lines.
8. **Verify on the GPU.** Launch the PTX checksum kernel (per-block 64-bit FNV-1a over u64 words, reduced
   on the host). Also `cuMemcpyDtoH` the whole buffer, poisoned before each copy. Then read the same range
   with the CPU (`O_DIRECT` into a host buffer, untimed). The GPU checksum, the DtoH bytes and the CPU
   bytes must all match, and no `0xDEADBEEF` word may survive where the disk has none.
9. **Bounce baseline.** Time `O_DIRECT` into pinned host memory (`cuMemHostAlloc`) followed by
   `cuMemcpyHtoD` for the same range. Print both GB/s figures and a PASS/FAIL line. Exit codes: 0 pass,
   1 verify fail, 2 setup refused, 3 fallback detected, 124 watchdog.
10. **Lifetime.** `cuMemUnmap` and `cuMemRelease` while the binding is still mapped. The binding must
    still read back the data (the pin holds). Then munmap and close. A fresh allocation of the same size,
    bound again, must report `added_bytes == 0` when it lands on the same frames, or register new runs
    otherwise.

### Failure modes and how the tool reports them

| Symptom | Cause | Detected by |
| --- | --- | --- |
| `EREMOTEIO` / `EIO` on read | md/dm device, or `pci_p2pdma_distance` refused the host bridge | read errno; preflight; dmesg |
| Data correct but no DMA (CPU copy into the mapping) | `O_DIRECT` silently not honoured, buffered path | `F_GETFL`, mincore residency > 0, GB/s far below baseline |
| Bounce through swiotlb | IOMMU treats the device as untrusted, or bounce for alignment | `io_tlb_used` delta |
| Mapping is host RAM | bind or mmap went wrong | pagemap PFN outside BAR1 |
| NVMe wrote the wrong VRAM | page order or offset bug, or BAR1 not identity | tag check, canary survives, checksum mismatch |
| Stale data seen by CUDA | GPU L2 not observing BAR1 writes | canary visible to the kernel but not to DtoH; mismatch |
| IOMMU fault, AER | IOVA or BAR routing | `/dev/kmsg` delta |
| Low GB/s | GPU link trained down, shallow queue (128 KiB max request) | `LnkSta`, `--qd` sweep |
| `EOPNOTSUPP` / `ENOTTY` / `EINVAL` on bind | param off, bridge UVM, compressed kind or unaligned extent | ioctl errno, printed with the reason |

## Risks to verify on hardware first

- `pci_p2pdma_distance` accepts this GPU and NVMe pair through the host bridge (expected on AMD
  family ≥ 0x17, as `PCI_P2PDMA_MAP_THRU_HOST_BRIDGE` under the IOMMU).
- PAT: there must be no "conflicting memory types" message, and `pat_memtype_list` must show WC for the runs.
- BAR1 writes from a peer must be visible to CUDA after completion (L2). Step 8 checks this.
- Ubuntu 6.8 backports may differ from upstream v6.8. The symbols and the NVMe queue flag are confirmed
  present.

## Files the implementation touches

- `kernel-open/nvidia/p2pmem.c`, `p2pmem.h` (new): module parameter, per-GPU runs and bindings, bind,
  mmap, release, revoke.
- `kernel-open/Kbuild`: add `nvidia/p2pmem.o` to `nvidia_rs-y`.
- `kernel-open/nvidia/dmabuf_p2p.c`, `dmabuf_p2p.h`: one accessor that takes an fd, does `dma_buf_get` and
  the ops check, refuses revoked, raw or partly filled buffers, and returns the extents as BAR1 offsets
  plus the pins. The private struct stays private.
- `kernel-open/nvidia/uvm_node.c`: `NV_RS_UVM_P2PMEM_BIND` dispatch and its params struct.
- `kernel-open/nvidia/rmapi_node.c`: call `nv_rs_p2pmem_revoke_pdev()` in
  `nv_rs_rmapi_node_gpu_remove_dev` before `nv_rs_dmabuf_revoke_pdev`, and
  `nv_rs_p2pmem_removal_done()` at its end; binds over a GPU are refused in between.
- `src/nvidia/kernel/rmapi_node.rs`: `nv_rs_rmapi_dmabuf_pin_p2pmem_ok(node, pin, bar1_end) -> i32`
  under the RM lock (`nv_rs_dmabuf_pins_p2pmem_ok()` in `rmapi_node.c` takes it). It looks the pin up
  in the export pin table (`Table::export_pin_backing`, which keeps the PTE kind), refuses a
  compressible kind (`memory::is_turing_compressible_kind`) and a range not covered by `bar1_mapped`.
  `nv_rs_p2pmem_plan()` wraps the run planner for `p2pmem.c`.
- `src/nvidia/Makefile` and `tools/vm/build_guest_test.sh`: both exports in the `-u` lists; the guest
  build also compiles `p2pmem.c`.
- `src/nvidia/src/gpu/p2pmem.rs`: the pure run-coverage planner (`plan`), tests in `p2pmem_tests.rs`.
- `kernel-open/nvidia/vma_compat.h`: `nv_rs_vm_flags_set`/`_clear`, moved out of `rmapi_node.c` so
  `p2pmem.c` shares them.
- `tools/nv_rs_dmabuf.h`: mirror of the bind params. `tools/vram_p2pmem_nvme_test.c` (new): the test tool.
- `docs/PARITY_AND_UNLOCKS.md`: list this as an nvidia_rs extension with no stock counterpart.
  `docs/KERNEL_COMPAT.md`: `CONFIG_PCI_P2PDMA` and the 6.2+ (`FOLL_PCI_P2PDMA`) requirement. Without
  `CONFIG_PCI_P2PDMA`, the header stubs make bind return `-EOPNOTSUPP`.
