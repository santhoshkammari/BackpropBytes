# 094 — ndarray data buffer

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The ndarray data buffer is the memory that backs the array: `ndarray.data` is a Python buffer object pointing to the start of the array's data, and the memory is owned either by the array itself or by a base object — `ndarray.base` — the latter being what makes views possible ("different ndarrays can share the same data, so that changes made in one ndarray may be visible in another"). Array memory can live in Python strings, memoryview objects, or objects implementing the array interface. At construction, the low-level `ndarray(shape, dtype,float64, buffer=None, offset=0, strides=None, order=None)` accepts an object exposing the buffer protocol plus an offset, in which case all keywords are interpreted; with buffer None only shape, dtype and order are used. The ctypes contract exposes `ctypes.data` as a pointer to a memory area that may be misaligned or byte-swapped, and the array interface (`__array_interface__` / `__array_struct__`) is the Python/C-side view that any reader must respect.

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

### Source 2: NumPy 1.23 reference — the low-level ndarray constructor and buffer/offset/strides
**URL:** https://numpy.org/doc/1.23/numpy-ref.pdf
**Author:** NumPy Documentation

- "`buffer` (object exposing buffer interface, optional): Used to fill the array with data."
- "`offset` (int, optional): Offset of array data in buffer."
- "`ctypes.data` (ctypes.c_void_p, ctypes.c_size_t): A pointer to the memory area of the array as a Python integer. This memory area may contain data that is not aligned, or not in correct byte-order."
- "User Beware! The value of this attribute is exactly the same as self._array_interface_['data'][0]. Note that unlike data_as, a reference will not be kept to the array: code like ctypes.c_void_p((a + b).ctypes.data) will result in a pointer to a deallocated array."
- "`ctypes.strides` (c_intp*self.ndim): A ctypes array of length self.ndim... This strides information is important for showing how many bytes must be jumped to get to the next element in the array."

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
