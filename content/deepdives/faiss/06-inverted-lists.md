# 06. Inverted lists: the storage under IVF

> Scope: `faiss/invlists/` (all files), `faiss/impl/mapped_io.*`, `faiss/impl/zerocopy_io.*`, `faiss/impl/InvertedListScannerStats.h`. Source: FAISS commit e280b7c.

## In one picture

```mermaid
flowchart TD
    IL["InvertedLists: nlist, code_size"]
    IL --> A["ArrayInvertedLists: one vector of codes and ids per list"]
    A --> AP["ArrayInvertedListsPanorama: level layout"]
    IL --> O["OnDiskInvertedLists: mmap file with slots"]
    O --> M["mapped_io and zerocopy_io"]
    IL --> R["ReadOnlyInvertedLists"]
    R --> HS["HStackInvertedLists: concatenate"]
    R --> VS["VStackInvertedLists: stack lists"]
    R --> SL["SliceInvertedLists: id range"]
    R --> MK["MaskedInvertedLists: first non-empty"]
    R --> SW["StopWordsInvertedLists: skip long lists"]
    R --> CAP["CappedInvertedLists: cap scan length"]
    IL --> BL["BlockInvertedLists: SIMD block layout"]
    BL --> CP["CodePacker"]
    IL --> DM["DirectMap: id to list and offset"]
    IL --> IO["InvertedListsIOHook: read and write"]
    IL --> SSD["RaBitQSSDInvertedLists: memory plus O_DIRECT file"]
    SSD --> AIO["DiskIOBackend: libaio"]
```

An inverted list is a bucket: a list number, a set of ids, and one code per id. IVF search reads the lists of the nearest centroids and scans them. The `InvertedLists` classes are the storage layer for those buckets, separated from the index logic so that the same IVF code can run on RAM, on a mmapped file, on an SSD, or on a stack of other lists.

## What this part does

`InvertedLists` is an abstract sparse matrix:

- **Shape:** `nlist` rows, each row a variable-length list of `(id, code)` entries. `code_size` bytes per code.
- **Read API:** `list_size(list_no)`, `get_codes(list_no)`, `get_ids(list_no)`, `release_codes`, `release_ids`, `get_single_id`, `get_single_code`, `prefetch_lists`.
- **Write API:** `add_entry`, `add_entries`, `update_entry`, `update_entries`, `resize`, `reset`.
- **Iterator API:** `is_empty(list_no)`, `get_iterator(list_no)`, with an optional `InvertedListsIterator` that yields `(id, code)` pairs. This is how a scan can stream codes without materializing an array.
- **High level:** `merge_from(other, add_id)`, `copy_subset_to(other, subset_type, a1, a2)`, `imbalance_factor()`, `print_stats()`, `compute_ntotal()`.

The concrete classes implement that interface for different media and layouts. Inputs are ids and codes from IVF add; outputs are pointers (or iterators) consumed by IVF scanners.

## File map

| Path | What it does |
|---|---|
| `invlists/InvertedLists.h` / `.cpp` | The interface, `InvertedListsIterator`, `ArrayInvertedLists`, `ArrayInvertedListsPanorama`, `ReadOnlyInvertedLists`, `HStack`, `VStack`, `Slice`, `Masked`, `StopWords`, `Capped`, `ScopedIds`/`ScopedCodes`. |
| `invlists/OnDiskInvertedLists.h` / `.cpp` | Memory-mapped file storage with per-list slots, power-of-two capacity, free list, locking and prefetch threads. |
| `invlists/BlockInvertedLists.h` / `.cpp` | Block-organized codes for fast-scan indexes, with a `CodePacker`. |
| `invlists/DirectMap.h` / `.cpp` | Map from external id to `(list_no, offset)` encoded as one `uint64_t`; array or hash table. |
| `invlists/InvertedListsIOHook.h` / `.cpp` | Registry of read/write hooks keyed by a four-character type tag, so new list types can serialize themselves. |
| `invlists/DiskIOBackend.h` / `.cpp` | One-thread asynchronous reads with Linux libaio: `stage`, `submit`, `reap`, `wait_all`. |
| `invlists/RaBitQSSDInvertedLists.h` / `.cpp` | RaBitQ codes split between RAM batches and an `O_DIRECT` file, with pages, extents and libaio reads. |
| `impl/mapped_io.*`, `impl/zerocopy_io.*` | Helpers for mapping files and borrowing buffers without copying. |
| `impl/InvertedListScannerStats.h` | Counters passed through scanners and result handlers. |

## How it works, step by step

### 1. The interface and its ownership rules

The header states the threading contract: concurrent reads are allowed, concurrent updates are allowed, but `resize` and `add_entries` may only run concurrently on *different* lists.

`get_codes` and `get_ids` may return a pointer into internal storage or a freshly allocated buffer. The matching `release_*` call decides which. `ScopedCodes` and `ScopedIds` are RAII wrappers that call release in their destructor, so scanners cannot forget it.

`get_single_code` is the random-access variant: for a normal array it is `codes + offset * code_size`, for a block layout it must unpack one code, and for Panorama it reassembles the vector from levels.

`prefetch_lists(list_nos, n)` is a hint: touch the pages of the lists that the next scan will read. On disk-backed lists this launches parallel reads.

The lifetime of a code buffer:

```mermaid
flowchart TD
    S["scanner needs list l"] --> G["get_codes l and get_ids l"]
    G --> W{"which storage?"}
    W --> AR["Array: pointer into the stored vectors"]
    W --> OD["OnDisk: mapped or read from the file"]
    W --> BL["Block: packed block, or unpack one code"]
    W --> SD["RaBitQ SSD: read through the disk backend"]
    AR --> SC["scan the codes"]
    OD --> SC
    BL --> SC
    SD --> SC
    SC --> RE["release_codes l and release_ids l"]
    RE --> F{"was a temporary buffer allocated?"}
    F -->|"no"| N["nothing to free"]
    F -->|"yes"| FREE["free the buffer"]
```

`ScopedCodes` and `ScopedIds` run the release step in their destructor, so an exception cannot leak a buffer.

### 2. `ArrayInvertedLists`: the default

```cpp
struct ArrayInvertedLists : InvertedLists {
    std::vector<MaybeOwnedVector<uint8_t>> codes;  // nlist
    std::vector<MaybeOwnedVector<idx_t>> ids;      // nlist
    ...
};
```

Each list is a growable byte vector for codes and an id vector. `add_entries` appends, `update_entries` overwrites a slice, `resize` grows or shrinks. `permute_invlists(map)` reorders lists, used when an index is reordered. `MaybeOwnedVector` again allows a list to borrow a buffer instead of owning it.

This is the structure that `IndexIVF` uses by default, and the one the GPU transfers to and from (section 12).

`ArrayInvertedListsPanorama` extends it with `cum_sums` per list and a `Panorama` codec: codes are stored by level, and `get_single_code` reconstructs one vector. Its iterator throws, because streaming a level layout would require reassembling vectors anyway.

### 3. Meta-inverted lists: views and filters

The stack/slice classes treat the list matrix as a matrix:

| Class | View |
|---|---|
| `HStackInvertedLists` (alias `ConcatenatedInvertedLists`) | Horizontal stack: list `i` is the concatenation of list `i` of each input. |
| `VStackInvertedLists` | Vertical stack: the lists of several inputs are laid one after another, with cumulative sizes `cumsz`. |
| `SliceInvertedLists(il, i0, i1)` | Keeps ids in `[i0, i1)` of the underlying lists. |
| `MaskedInvertedLists(il0, il1)` | Use `il0`'s list if non-empty, else `il1`'s. |
| `StopWordsInvertedLists(il, maxsize)` | Hides lists longer than `maxsize` (they are treated as empty). |
| `CappedInvertedLists(il, maxsize)` | Caps each list's scanned size to `maxsize` but still allows writes; `real_list_size()` gives the true size. |

All except `CappedInvertedLists` are read-only: their write methods throw. These views are how FAIR composes indexes without copying data: a sliced index for id-range experiments, a masked index to replace hot lists, a capped index to bound scan cost.

### 4. `OnDiskInvertedLists`: RAM-sized index on a file

The design is a memory-mapped file (`ptr`, `totsize`) plus a vector of `OnDiskOneList { size, capacity, offset }` per list. Each list occupies `capacity * code_size` bytes of codes followed by `capacity * sizeof(idx_t)` bytes of ids. `size` entries are used.

- **Add/resize:** capacity is rounded up to a power of two. If the list must grow, `allocate_slot(capacity)` looks in `slots`, a free list sorted by size, or extends the mapping (`update_totsize`). Old data is copied to the new slot and the old one is freed.
- **Concurrency:** `LockLevels* locks` protects the free list and per-list resizes. Reads are lock-free.
- **Prefetch:** `prefetch_lists` starts `prefetch_nthread` threads that touch the requested lists in parallel, tracked by `OngoingPrefetch`.
- **Bulk load:** `merge_from_multiple(ils, n_il, shift_ids)` copies several in-memory lists into a compact file. This is much faster than adding one entry at a time, as the header notes.
- **Crop:** `crop_invlists(l0, l1)` limits which lists are visible without touching the mapped region.
- **Read-only mode:** `read_only` maps the file without write access.

`mapped_io` and `zerocopy_io` implement the mapping and the borrowed-buffer paths.

### 5. Block layout for fast scan

`BlockInvertedLists(nlist, vec_per_block, block_size)` (or with a `CodePacker`) stores codes as aligned blocks: `n_per_block` codes per `block_size`-byte block. `code_size` is `INVALID_CODE_SIZE` (`(size_t)-1`) because one code is not addressable: you can only read a block. `get_codes` returns the block array of a list, and `add_entries` expects block-aligned, zero-padded data. This is the storage of the IVF fast-scan indexes (section 07), and the packer is the same `CodePacker` used by flat fast scan (section 04).

### 6. Direct map: from id back to a list

`DirectMap` answers "where is vector id 12345?". The answer is a `uint64_t` LO value: `list_no << 32 | offset` (`lo_build`, `lo_listno`, `lo_offset`). Three types:

- `NoMap`: no mapping.
- `Array`: for sequential ids only; `array[id]` is the LO value.
- `Hashtable`: `unordered_map<idx_t, idx_t>` for arbitrary ids.

`set_type()` allocates the structure. `DirectMapAdd` collects additions for a whole batch and writes them under a lock at the end, which is thread safe. `remove_ids(sel, invlists)` and `update_codes(...)` use the map to edit entries in place, which avoids scanning every list.

### 7. IO hooks

Serialization of list types is extensible. `InvertedListsIOHook` is registered per type tag (four characters) with `add()` and looked up with `lookup(tag)`. `write(ils, writer)` and `read(reader, io_flags)` are virtual. `ArrayInvertedLists`, `OnDiskInvertedLists`, `BlockInvertedLists` and others register their own hooks, so `index_io` (section 10) does not need to know every list class. `read_ArrayInvertedLists(...)` handles the case where a file says "array" but the reader wants another concrete type.

### 8. Disk IO and the RaBitQ SSD lists

`DiskIOBackend` wraps one Linux libaio context: `stage(fd, buf, len, offset, user_data)` queues a read, `submit()` sends it, `reap(user_data, res, max, min_nr)` waits for completions. It records the pid that created the context and refuses to be used after a fork (`owned_by_this_process`), because an aio context belongs to its process.

`RaBitQSSDInvertedLists` uses it. Each vector's RaBitQ code is split:

- **In memory:** batches of 32 vectors (the fast-scan block size). A batch holds the sign bits for dimensions `[0, mem_dim)` in fast-scan layout, followed by three float arrays of 32 values: `f_add`, `f_rescale`, `f_error`.
- **On file:** one fixed record per vector: sign bits for `[mem_dim, d)`, the extra-bit code, two extra factors, and the id. Records sit in pages of `page_size` (a multiple of the 4096-byte sector) and never straddle a page. Lists own a few extents, so records stay in add order and one page is one aligned read.

The file is opened with `O_DIRECT`, so reads hit the device, not the page cache. Searches use one libaio context per thread, kept between searches. `append()` is the only write path; the generic `add_entries`/`update_entries`/`get_codes` are not supported. `read_index` makes the lists read-only and does not open the file; `IndexIVFRaBitQSSD::attach_file` does. This class is a good example of FAISS's design: the storage interface is narrow enough that an SSD-backed, direct-IO implementation fits behind it.

## Key data structures

| Name | Header | Main members |
|---|---|---|
| `InvertedLists` | `InvertedLists.h` | `nlist`, `code_size`, `use_iterator`; read/write/iterator/merge/subset methods. |
| `InvertedListsIterator` | `InvertedLists.h` | `is_available`, `next`, `get_id_and_codes`, `has_search_callbacks_`, `on_distance_computed`, `on_heap_changed`. |
| `ArrayInvertedLists` | `InvertedLists.h` | `codes`, `ids`: vectors of `MaybeOwnedVector` per list. |
| `OnDiskOneList` | `OnDiskInvertedLists.h` | `size`, `capacity`, `offset`. |
| `OnDiskInvertedLists` | same | `lists`, `slots`, `filename`, `totsize`, `ptr`, `read_only`, `locks`, `pf`. |
| `BlockInvertedLists` | `BlockInvertedLists.h` | `n_per_block`, `block_size`, `packer`, `codes` (aligned tables), `ids`. |
| `DirectMap` | `DirectMap.h` | `type`, `array`, `hashtable`. |
| `DiskIOBackend` | `DiskIOBackend.h` | `ctx`, `pid`, `max_events`, `iocbs`, `events`; `stage`, `submit`, `reap`. |
| `RaBitQSSDInvertedLists` | `RaBitQSSDInvertedLists.h` | `d`, `mem_dim`, `ex_bits`, `batch_bytes`, `record_size`, `page_size`, `filename`, `fd`, `read_only`. |

## Pseudocode

```text
# IVF scanning a list, simplified
scan_list(list_no, query):
    n = invlists.list_size(list_no)
    codes = invlists.get_codes(list_no)
    ids = invlists.get_ids(list_no)
    for i in 0 .. n-1:
        dis = distance_to_code(query, codes + i * code_size)
        if better than heap top: heap.replace_top(dis, ids[i])
    invlists.release_codes(list_no, codes)
    invlists.release_ids(list_no, ids)

# OnDisk add_entries, simplified
add_entries(list_no, n, ids, code):
    with lock(list_no):
        if list.size + n > list.capacity:
            newcap = next_power_of_two(list.size + n)
            off = allocate_slot(newcap)       # free slot or extend mapping
            copy old entries to off
            free_slot(list.offset, list.capacity)
            list.offset, list.capacity = off, newcap
        write codes and ids at list.offset + list.size
        list.size += n

# DirectMap lookup, simplified
get(id):
    if type == Array:      lo = array[id]
    elif type == Hashtable: lo = hashtable[id]
    else: throw
    return (lo_listno(lo), lo_offset(lo))
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `InvertedLists::use_iterator` | `InvertedLists.h` | Prefer the iterator API over `get_codes`/`get_ids`. |
| `InvertedLists::subset_type_t` | `InvertedLists.h` | Which subset `copy_subset_to` copies: id range, id mod, element range, list fraction, list range. |
| `DirectMap::type` | `DirectMap.h` | `NoMap`, `Array` or `Hashtable`. |
| `OnDiskInvertedLists::read_only` | `OnDiskInvertedLists.h` | Map the file read-only. |
| `OnDiskInvertedLists::prefetch_nthread` | same | Parallel prefetch threads. |
| `BlockInvertedLists::n_per_block`, `block_size` | `BlockInvertedLists.h` | SIMD layout of fast-scan codes. |
| `RaBitQSSDInvertedLists::mem_dim`, `ex_bits` | `RaBitQSSDInvertedLists.h` | How much of the code stays in RAM and how many extra bits per dimension. |
| `DiskIOBackend::max_events` | `DiskIOBackend.h` | Async reads in flight. |
| `io_flags` | `index_io.h` (section 10) | `IO_FLAG_MMAP`, `IO_FLAG_ONDISK_SAME_DIR`, `IO_FLAG_SKIP_IVF_DATA`, ... |

## How it connects

- **Downward:** uses `MetricType`/`idx_t` (02), aligned tables (01), `CodePacker` (04), the Panorama codec (03), and file mapping helpers.
- **Upward:** `IndexIVF` (07) owns an `InvertedLists*` and a `DirectMap`; fast-scan IVF uses `BlockInvertedLists`; `IndexIVFRaBitQSSD` uses the SSD lists; the GPU layer (12) copies to and from `ArrayInvertedLists`.
- **Sideways:** `InvertedListsIOHook` plugs into `index_io` (10); `DiskIOBackend` shares the libaio idea with the SSD storage but stays independent of the search code.

## Not confirmed

- `mapped_io` and `zerocopy_io` were listed and skimmed, not read line by line; the exact flags they support are in their headers.
- The performance claims about prefetching and bulk load come from comments in `OnDiskInvertedLists.h`, not from measurements here.
- `RaBitQSSDInvertedLists`'s page and extent allocation was read from its header comment and class fields; the full allocation code in the `.cpp` was not traced.
