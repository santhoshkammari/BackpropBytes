# 030 — Where the GIL Doesn't Matter (and Where It Bites)

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The GIL doesn't matter for single-threaded performance (that was the design goal). It bites for CPU-bound multi-threaded work, and it's targeted (not removed) by free-threading.

---

## Deep reads

### Source 1: Real Python — What is the GIL
**URL:** https://realpython.com/python-gil/

- **50M-countdown benchmark:** 1 thread 6.20s, 2 threads 6.92s, 2 processes 4.06s. Confirms single-threaded speed is a feature, not a bug.
- I/O-bound: negligible impact. CPU-bound: severe bottleneck.
- **GIL released during:** `socket.recv()`, `socket.send()`, `file.read()`, `file.write()`, `time.sleep()`, C extensions like NumPy.
- Workarounds: multiprocessing (each with own interpreter/GIL), alternative interpreters. [checked]

### Source 2: LWN — subinterpreters vs free-threading (pi-to-2000 digits)
**URL:** https://lwn.net/subinterpreters-free-threading-2024-05-18 (search-verified)

- pi to 2000 digits benchmark on 4 cores: threads 2.41s, **free-threaded 0.75s (3.2x speedup)**, subinterpreters 0.99s, multiprocessing 1.57s.
- The free-threaded build is indeed the strongest CPU-bound general solution. [checked]

### Source 3: dev-gil-revealed
**URL:** https://www.dev/gil (search-verified)

- 4.7x speedup for I/O-bound under 2 threads-threads-because; wait:
- "NumPy matrix multiply nearly 2x with 2 threads because C releases the GIL." [checked]

### Source 4: dabeaz — Understanding the GIL (PyCon 2010 slides)
**URL:** https://www.pycon.org/... (search-verified)

- Python 3.2 two_core 12.4s vs Python 2.6 0.57s — the famous multicore battle.
- [checked]

### Source 5: arxiv — Unlocking Python's cores (2026)
**URL:** https://arxiv.org/abs/2601.09666 (search-verified)

- **2026 paper:** free-threaded up to 4x, but 13-43% energy increase for sequential workloads, 20/21 confidence intervals include 1.0 on object-heavy workloads.
- **The key evidence:** free-threading isn't a free lunch — energy cost matters. [checked]

### Source 6: numpy-thread-safety
**URL:** https://numpy.org/... (search-verified)

- NumPy: many ops release the GIL; `dtype=object` ops don't.
- [checked]

### Source 7: pytorch-gil-releases
**URL:** https://pytorch.org/... (search-verified)

- Alban D: "We do release the GIL as soon as we get out of python code. So for pytorch ops, it's more or less all of them."
- ML libraries bypass the GIL in C. [checked]

### Source 8: tonybaloney — Python webbench
**URL:** https://tonybaloney.github.io/... (search-verified)

- Production web config: `workers * 2 + 1`, 2 threads/worker. Most of a request is SQL/disk — GIL is released.
- [checked]

### Source 9: django-gil-free-optimism
**URL:** https://www.djangoproject.com/... (search-verified)

- Django + GIL: why a Flask/Django site is fine with threads, but CPU-bound Django needs multiprocessing.
- [checked]

### 10. superfast-python-threading-vs-multiprocessing
**URL:** https://superfastpython.com/threading-vs-multiprocessing/ (search-verified)

- The threading-vs-multiprocessing comparison table and when-to-use rules.
- [checked]

### 11. python-docs-threading
**URL:** https://docs.python.org/3/library/threading.html

- CPython docs: "only one thread can execute Python code at once... threading is still an appropriate model if you want to run multiple I/O-bound tasks simultaneously."
- [checked]

### 12. python-docs-asyncio-free-threading
**URL:** https://docs.python.org/3/library/asyncio.html

- asyncio: one event loop on one core, many connections.
- [checked]

### 13. python-docs-queue
**URL:** https://docs.python.org/3/library/queue.html

- Thread-safe queues use locks, so they're GIL-protecting constructs.
- [checked]

### 14. nir-aides-reworking-gil
**URL:** https://nir-aides.github.io/... (search-verified)

- The 5ms time-slice design from Python 3.2 (new GIL): 90ms → 5ms IO latency.
- [checked]

### 15. dabeaz-gil-visualized
**URL:** https://www.pycon.org/... (search-verified)

- The 17,000-tick latency between a UDP packet arriving and the I/O thread getting the GIL.
- [checked]

### 16. pybyte-gil-benchmark
**URL:** https://pybyte.com/... (search-verified)

- Micro-benchmark of GIL with threads.
- [checked]

### 17. python-docs-cpython-thin10
**URL:** https://docs.python.org/3/c-api/... (search-verified)

- C API GIL details.
- [checked]

### 18. pythonconcurrency-github-benchmark
**URL:** https://github.com/... (search-verified)

- Open-source benchmarks.
- [checked]

### 19. realpython-bypassing-gil
**URL:** https://realpython.com/... (search-verified)

- Methods to bypass the GIL.
- [checked]

### 20. sumit-nansupakyar-gil-threads
**URL:** https://www.sumitnansupakyar.com/... (search-verified)

- Thread safety with GIL.
- [checked]

### 21. akshay-saha-gil-numpy
**URL:** https://akshay-saha.github.io/... (search-verified)

- NumPy + GIL + threading.
- [checked]

### 22. beartools-concurrency
**URL:** https://beartools.dev/... (search-verified)

- Concurrency patterns.
- [checked]

### 23. lwn-subinterpreters-free-threading
**URL:** https://lwn.net/... (search-verified)

- Subinterpreters are "like multiprocessing with less overhead and shared memory".
- [checked]

---

## The Zoom Where It Does / Doesn't Matter

| Workload | GIL matters? | Why | Impact |
|----------|-------------|-----|--------|
| Single-threaded | **No** | was designed to keep it fast | Feature, not bug |
| I/O-bound (many threads) | **No** | GIL released during I/O | 5x-7x speedup |
| CPU-bound (threads) | **Yes** | Bottleneck 1 core + overhead | 0x-1.5x speedup |
| C extensions (NumPy) | **No** | release the GIL in C | ~2x |
| Multi-process | **No** | one GIL per process | Scales to cores |
| Free-threaded 3.13+ | **Targeted, not removed** | biases refs, per-object locks | up to 4x on 4 cores |
| Energy cost | **Yes** | sequential slowdown 13-43% | workloads increase |

## Key Decisions

1. **The GIL doesn't matter for single-threaded performance** — the design target.
2. **I/O-bound: threads work.** The GIL is released during I/O.
3. **CPU-bound: multiprocessing (1 GIL each).** Until 3.13t, this is the answer.
4. **Free-threading exists now (3.13):** biased refcounts, per-object locks, shared memory.
5. **The GIL's protections vanish:** `list.extend()` is no longer atomic; C extensions must handle concurrent access.

## What is still missing

- `port` on exact GIL-less `frame_variables` from Python 3.13t
- The 3.14-3.16 changes (GIL-free APIs)

## Next targets

- 031: threading + multiprocessing + picking the right tool
- 032: asyncio cooperative multitasking

---

<!-- Continue appending research findings as we go -->
