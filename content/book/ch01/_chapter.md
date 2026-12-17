# Chapter 1: Python & Programming Foundations

This chapter goes under the surface of the tools every ML engineer uses: Python itself, NumPy, Pandas, SciPy, plotting and Git.
After it you can explain what your code does at the byte, object and memory level, pick the right container, library and concurrency tool, and debug the silent bugs that throw no error.

```mermaid
flowchart LR
  S1["1. Python Basics"] --> S2["2. Object-Oriented Programming"] --> S3["3. NumPy"] --> S4["4. Pandas"] --> S5["5. SciPy"]
  S5 --> S6["6. Data Visualization"] --> S7["7. Version Control with Git"] --> S8["8. Python Under the Hood"] --> S9["9. Nice to Know"]
  S1 --- K1["UTF-8, floats, PyObject<br/>containers, DataLoader<br/>dunders, closures, with"]
  S2 --- K2["encapsulation, ABC/Protocol<br/>inheritance vs composition<br/>patterns, dataclasses"]
  S3 --- K3["strides and views<br/>broadcasting<br/>einsum"]
  S4 --- K4["BlockManager, index alignment<br/>groupby, transform vs agg<br/>merge, Copy-on-Write"]
  S5 --- K5["sparse CSR, truncated SVD<br/>optimize, stats<br/>KDTree limits"]
  S6 --- K6["Figure, Axes, Artist<br/>chart from question<br/>honest charts"]
  S7 --- K7["blobs, trees, commits<br/>three trees, refs<br/>reflog, DVC"]
  S8 --- K8["bytecode, refcount, GC<br/>GIL<br/>threads, processes, asyncio"]
  S9 --- K9["gotchas, decorators<br/>descriptors, metaclasses<br/>modern syntax"]
```
