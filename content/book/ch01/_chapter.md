# Chapter 1: Python & Programming Foundations

This chapter goes under the surface of the tools every ML engineer uses: Python itself, NumPy, Pandas, SciPy, plotting and Git.
After it you can explain what your code does at the byte, object and memory level, pick the right container, library and concurrency tool, and debug the silent bugs that throw no error.

```mermaid
flowchart LR
    accTitle: Chapter 1: Python & Programming Foundations
    accDescr: Flowchart: 1. Python Basics; 2. Object-Oriented Programming; 3. NumPy; 4. Pandas; 5. SciPy; 6. Data Visualization; ...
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

<figure class="dg">
<svg viewBox="0 0 480 436" role="img" aria-label="Chapter 1 map: Python basics leads to OOP, Python under the hood, and NumPy. OOP leads to Nice to know. NumPy leads to Pandas and SciPy. Pandas leads to Visualization. Git versions all of it."><title>Chapter 1 map: Python basics leads to OOP, Python under the hood, and NumPy. OOP leads to Nice to know. NumPy leads to Pandas and SciPy. Pandas leads to Visualization. Git versions all of it.</title><desc>Numbers give the reading order; each arrow points from a section to a section that builds on it.</desc>
<defs><marker id="b0100a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0100b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="10" y="28">language</text>
<text class="s m" x="470" y="28" text-anchor="end">data stack</text>
<rect class="bxa" x="165" y="46" width="150" height="46" rx="5"/>
<text x="240" y="64.9" text-anchor="middle">1 Python basics</text>
<text class="s m" x="240" y="82.2" text-anchor="middle">UTF-8, PyObject</text>
<rect class="bx" x="10" y="132" width="150" height="46" rx="5"/>
<text x="85" y="150.9" text-anchor="middle">2 OOP</text>
<text class="s m" x="85" y="168.2" text-anchor="middle">ABC, dataclasses</text>
<rect class="bx" x="165" y="132" width="150" height="46" rx="5"/>
<text x="240" y="150.9" text-anchor="middle">8 Under the hood</text>
<text class="s m" x="240" y="168.2" text-anchor="middle">refcount, GIL</text>
<rect class="bxa" x="320" y="132" width="150" height="46" rx="5"/>
<text x="395" y="150.9" text-anchor="middle">3 NumPy</text>
<text class="s m" x="395" y="168.2" text-anchor="middle">strides, views</text>
<rect class="bx" x="10" y="218" width="150" height="46" rx="5"/>
<text x="85" y="236.9" text-anchor="middle">9 Nice to know</text>
<text class="s m" x="85" y="254.2" text-anchor="middle">descriptors</text>
<rect class="bx" x="165" y="218" width="150" height="46" rx="5"/>
<text x="240" y="236.9" text-anchor="middle">5 SciPy</text>
<text class="s m" x="240" y="254.2" text-anchor="middle">sparse, optimize</text>
<rect class="bxa" x="320" y="218" width="150" height="46" rx="5"/>
<text x="395" y="236.9" text-anchor="middle">4 Pandas</text>
<text class="s m" x="395" y="254.2" text-anchor="middle">align, groupby</text>
<rect class="bxa" x="320" y="304" width="150" height="46" rx="5"/>
<text x="395" y="322.9" text-anchor="middle">6 Visualization</text>
<text class="s m" x="395" y="340.2" text-anchor="middle">Figure, Axes</text>
<path class="ln" d="M190,92 L92,130" marker-end="url(#b0100a)"/>
<path class="ln" d="M240,92 V130" marker-end="url(#b0100a)"/>
<path class="la" d="M290,92 L388,130" marker-end="url(#b0100b)"/>
<path class="ln" d="M85,178 V216" marker-end="url(#b0100a)"/>
<path class="la" d="M395,178 V216" marker-end="url(#b0100b)"/>
<path class="ln" d="M362,178 L280,216" marker-end="url(#b0100a)"/>
<path class="la" d="M395,264 V302" marker-end="url(#b0100b)"/>
<rect class="bx dash" x="10" y="378" width="460" height="46" rx="5"/>
<text x="240" y="397" text-anchor="middle">7 Git: versions all the code above</text>
<text class="s m" x="240" y="414" text-anchor="middle">DVC keeps big data out of Git</text>
</svg>
<figcaption>Numbers give the reading order; each arrow points from a section to a section that builds on it.</figcaption>
</figure>
