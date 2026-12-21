# 094 — ndarray data buffer

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The ndarray data buffer is the memory that backs the array: `ndarray.data` is a Python buffer object pointing to the start of the array's data, and the memory is owned either by the array itself or by a base object — `ndarray.base` — the latter being what makes views possible ("different ndarrays can share the same data, so that changes made in one ndarray may be visible in another"). Array memory can live in Python strings, memoryview objects, or objects implementing the array interface. At construction, the low-level `ndarray(shape, dtype,float64, buffer=None, offset=0, strides=None, order=None)` accepts an object exposing the buffer protocol plus an offset, in which case all keywords are interpreted; with buffer None only shape, dtype and order are used. The ctypes contract exposes `ctypes.data` as a pointer to a memory area that may be misaligned or byte-swapped, and the array interface (`__array_interface__` / `__array_struct__`) is the Python/C-side view that any reader must respect.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="a is np.arange(8.0) and owns a 64-byte buffer. v equals a[2:5] owns no data: its base is a and its data pointer is a.data plus 16 bytes, covering a[2] to a[4]. Writing v[0] = 99 changes a[2]."><title>a is np.arange(8.0) and owns a 64-byte buffer. v equals a[2:5] owns no data: its base is a and its data pointer is a.data plus 16 bytes, covering a[2] to a[4]. Writing v[0] = 99 changes a[2].</title><desc>A view has no memory of its own: its base is the owner, and its data pointer is just an offset into the same bytes.</desc>
<defs><marker id="d113a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">one buffer, two arrays</text>
<text class="s mono" x="20" y="46">a = np.arange(8.0); v = a[2:5]</text>
<rect class="bxa" x="20" y="60" width="120" height="52" rx="5"/>
<text x="80" y="82" text-anchor="middle">a</text>
<text class="s" x="80" y="101" text-anchor="middle">owns the data</text>
<path class="la" d="M140,86 H158" marker-end="url(#d113a)"/>
<rect class="bx" x="160" y="70" width="37" height="32"/><text class="s mono" x="178.5" y="91" text-anchor="middle">0</text><text class="s m" x="178.5" y="118" text-anchor="middle">+0</text>
<rect class="bx" x="197" y="70" width="37" height="32"/><text class="s mono" x="215.5" y="91" text-anchor="middle">1</text><text class="s m" x="215.5" y="118" text-anchor="middle">+8</text>
<rect class="bxo" x="234" y="70" width="37" height="32"/><text class="s mono" x="252.5" y="91" text-anchor="middle">99</text><text class="s m" x="252.5" y="118" text-anchor="middle">+16</text>
<rect class="bx" x="271" y="70" width="37" height="32"/><text class="s mono" x="289.5" y="91" text-anchor="middle">3</text><text class="s m" x="289.5" y="118" text-anchor="middle">+24</text>
<rect class="bx" x="308" y="70" width="37" height="32"/><text class="s mono" x="326.5" y="91" text-anchor="middle">4</text><text class="s m" x="326.5" y="118" text-anchor="middle">+32</text>
<rect class="bx" x="345" y="70" width="37" height="32"/><text class="s mono" x="363.5" y="91" text-anchor="middle">5</text><text class="s m" x="363.5" y="118" text-anchor="middle">+40</text>
<rect class="bx" x="382" y="70" width="37" height="32"/><text class="s mono" x="400.5" y="91" text-anchor="middle">6</text><text class="s m" x="400.5" y="118" text-anchor="middle">+48</text>
<rect class="bx" x="419" y="70" width="37" height="32"/><text class="s mono" x="437.5" y="91" text-anchor="middle">7</text><text class="s m" x="437.5" y="118" text-anchor="middle">+56</text>
<text class="s m" x="456" y="136" text-anchor="end">byte offset</text>
<path class="la" d="M234,126 V132 H345 V126"/>
<rect class="bx" x="20" y="160" width="120" height="52" rx="5"/>
<text x="80" y="182" text-anchor="middle">v</text>
<text class="s" x="80" y="201" text-anchor="middle">base = a</text>
<path class="la" d="M140,190 H289 V136" marker-end="url(#d113a)"/>
<text class="s ac" x="150" y="208">data = a.data + 16 B</text>
<text class="s mono ok" x="20" y="246">v[0] = 99  →  a[2] is 99 too</text>
</svg>
<figcaption>A view has no memory of its own: its base is the owner, and its data pointer is just an offset into the same bytes.</figcaption>
</figure>

## Deep reads

### Source 1: NumPy docs — the ndarray data attribute, buffer objects, base and the array interface
**URL:** https://numpy.org/doc/stable/reference/arrays.ndarray.html
**Author:** NumPy Documentation

- "`ndarray.data` — Python buffer object pointing to the start of the array's data."
- "Different ndarrays can share the same data, so that changes made in one ndarray may be visible in another. That is, an ndarray can be a 'view' to another ndarray, and the data it is referring to is taken care of by the 'base' ndarray. ndarrays can also be views to memory owned by Python strings or objects implementing the memoryview or array interfaces."
- "`ndarray.base` — Base object if memory is from some other object."
- "`ctypes.data` — A pointer to the memory area of the array as a Python integer. This memory area may contain data that is not aligned, or not in correct byte-order. The array flags and data-type of this array should be respected when passing this attribute to arbitrary C-code to avoid trouble that can include Python crashing."
- Array interface: `__array_interface__` (Python-side) and `__array_struct__` (C-side).
- "There are two modes of creating an array using __new__: 1. If buffer is None, then only shape, dtype, and order are used. 2. If buffer is an object exposing the buffer interface, then all keywords are interpreted."

<figure class="dg">
<svg viewBox="0 0 480 214" role="img" aria-label="A buffer b holds six float64 values 0.0 to 5.0 at bytes 0 to 40. np.ndarray with shape 3, buffer b, offset 8 and strides 16 starts at byte 8 and jumps 16 bytes each step, so it reads 1.0, 3.0 and 5.0 without copying."><title>A buffer b holds six float64 values 0.0 to 5.0 at bytes 0 to 40. np.ndarray with shape 3, buffer b, offset 8 and strides 16 starts at byte 8 and jumps 16 bytes each step, so it reads 1.0, 3.0 and 5.0 without copying.</title><desc>With a buffer, the constructor only sets a start offset and a stride: the three values are read in place from bytes 8, 24 and 40.</desc>
<defs><marker id="d113b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="20" y="22">x = np.ndarray((3,), np.float64,</text>
<text class="s mono" x="20" y="40">  buffer=b, offset=8, strides=(16,))</text>
<path class="la" d="M30,108 Q80,62 133,106" marker-end="url(#d113b)"/>
<text class="s ac" x="74" y="74" text-anchor="middle">offset 8</text>
<path class="la" d="M135,108 Q205,62 273,106" marker-end="url(#d113b)"/>
<text class="s ac" x="205" y="74" text-anchor="middle">+16 B</text>
<path class="la" d="M275,108 Q345,62 413,106" marker-end="url(#d113b)"/>
<text class="s ac" x="345" y="74" text-anchor="middle">+16 B</text>
<rect class="bx" x="30" y="110" width="70" height="32"/><text class="s mono" x="65" y="131" text-anchor="middle">0.0</text><text class="s m" x="65" y="160" text-anchor="middle">byte 0</text>
<rect class="bxo" x="100" y="110" width="70" height="32"/><text class="s mono" x="135" y="131" text-anchor="middle">1.0</text><text class="s m" x="135" y="160" text-anchor="middle">byte 8</text>
<rect class="bx" x="170" y="110" width="70" height="32"/><text class="s mono" x="205" y="131" text-anchor="middle">2.0</text><text class="s m" x="205" y="160" text-anchor="middle">byte 16</text>
<rect class="bxo" x="240" y="110" width="70" height="32"/><text class="s mono" x="275" y="131" text-anchor="middle">3.0</text><text class="s m" x="275" y="160" text-anchor="middle">byte 24</text>
<rect class="bx" x="310" y="110" width="70" height="32"/><text class="s mono" x="345" y="131" text-anchor="middle">4.0</text><text class="s m" x="345" y="160" text-anchor="middle">byte 32</text>
<rect class="bxo" x="380" y="110" width="70" height="32"/><text class="s mono" x="415" y="131" text-anchor="middle">5.0</text><text class="s m" x="415" y="160" text-anchor="middle">byte 40</text>
<text class="s mono ok" x="20" y="196">x = [1. 3. 5.]  owns no data</text>
</svg>
<figcaption>With a buffer, the constructor only sets a start offset and a stride: the three values are read in place from bytes 8, 24 and 40.</figcaption>
</figure>

### Source 2: NumPy 1.23 reference — the low-level ndarray constructor and buffer/offset/strides
**URL:** https://numpy.org/doc/1.23/numpy-ref.pdf
**Author:** NumPy Documentation

- "`buffer` (object exposing buffer interface, optional): Used to fill the array with data."
- "`offset` (int, optional): Offset of array data in buffer."
- "`ctypes.data` (ctypes.c_void_p, ctypes.c_size_t): A pointer to the memory area of the array as a Python integer. This memory area may contain data that is not aligned, or not in correct byte-order."
- "User Beware! The value of this attribute is exactly the same as self._array_interface_['data'][0]. Note that unlike data_as, a reference will not be kept to the array: code like ctypes.c_void_p((a + b).ctypes.data) will result in a pointer to a deallocated array."
- "`ctypes.strides` (c_intp*self.ndim): A ctypes array of length self.ndim... This strides information is important for showing how many bytes must be jumped to get to the next element in the array."

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="ctypes.data is a plain integer address. For a temporary like a plus b, the array is freed after the line, so the pointer dangles. data_as returns a pointer that keeps a reference, so the array stays alive."><title>ctypes.data is a plain integer address. For a temporary like a plus b, the array is freed after the line, so the pointer dangles. data_as returns a pointer that keeps a reference, so the array stays alive.</title><desc>ctypes.data is only a number, so it does not keep a temporary array alive; data_as does.</desc>
<defs><marker id="d113c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d113d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="d113e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="20" y="22">p = c_void_p((a + b).ctypes.data)</text>
<text class="s m" x="20" y="52">during the line</text>
<text class="s m" x="260" y="52">after the line</text>
<rect class="bx" x="20" y="64" width="60" height="34" rx="5"/><text x="50" y="86" text-anchor="middle">p</text>
<path class="la" d="M80,81 H118" marker-end="url(#d113c)"/>
<rect class="bxa" x="120" y="64" width="110" height="34" rx="5"/><text x="175" y="86" text-anchor="middle">a + b</text>
<rect class="bx" x="260" y="64" width="60" height="34" rx="5"/><text x="290" y="86" text-anchor="middle">p</text>
<path class="lw dash" d="M320,81 H358" marker-end="url(#d113d)"/>
<rect class="bxw dash" x="360" y="64" width="100" height="34" rx="5"/><text class="wa" x="410" y="86" text-anchor="middle">freed</text>
<text class="s wa" x="260" y="122">p dangles: C code may crash</text>
<path class="gr" d="M20,146 H460"/>
<text class="s mono" x="20" y="172">p = t.ctypes.data_as(c_void_p)</text>
<text class="s ok" x="20" y="208">pointer keeps a</text>
<text class="s ok" x="20" y="226">reference to t</text>
<rect class="bx" x="260" y="194" width="60" height="34" rx="5"/><text x="290" y="216" text-anchor="middle">p</text>
<path class="lo" d="M320,211 H358" marker-end="url(#d113e)"/>
<rect class="bxo" x="360" y="194" width="100" height="34" rx="5"/><text class="ok" x="410" y="216" text-anchor="middle">t alive</text>
</svg>
<figcaption>ctypes.data is only a number, so it does not keep a temporary array alive; data_as does.</figcaption>
</figure>

### Source 3: NumPy 1.22 reference — the array interface, ctypes and the memory contract
**URL:** https://numpy.org/doc/1.22/numpy-ref.pdf
**Author:** NumPy Documentation

- "An instance of class ndarray consists of a contiguous one-dimensional segment of computer memory (owned by the array, or by some other object), combined with an indexing scheme that maps N integers into the location of an item in the block."
- "The data-type object associated with the array describes the format of each element in the array (its byte-order, how many bytes it occupies in memory, whether it is an integer, a floating point number, or something else, etc.)"
- "This memory area may contain data that is not aligned, or not in correct byte-order. The array flags and data-type of this array should be respected when passing this attribute to arbitrary C-code to avoid trouble that can include Python crashing."
- "ctypes.shape (c_intp*self.ndim): A ctypes array of length self.ndim... The ctypes array contains the shape of the underlying array."
- "The value of the ctypes.data pointer is exactly the same as self._array_interface_['data'][0]. Note that unlike data_as, a reference will not be kept to the array."

## The single fact

The ndarray data buffer is a Python buffer object owning the memory — owned by the array or by a base — readable through `ctypes.data` and the array interface, and the safety contract around pointers that may be misaligned or byte-swapped.

## Source list

1. `numpy-docs-data.md` — the data attribute, buffer object, base, ctypes.data, array interface
2. `numpy123-ref.md` — the constructor contract: buffer/offset, ctypes.data pointer safety
3. `numpy122-ref.md` — the array interface protocol and ctypes pointer contract
