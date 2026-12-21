# 152 — The Silent NaN Factory

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-27
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at
The silent NaN factory: pandas does not have one missing value — it has three sentinels, and each one behaves differently. `np.nan` is the NA sentinel for NumPy dtypes (float), and it is the special float that is **not equal to itself** — `np.nan == np.nan` is `False`. This makes equality tests silent failures: a boolean mask like `df == np.nan` returns all False even when the NaN is right there. `NaT` is the sentinel for dates, and `pd.NA` is the sentinel for nullable dtypes, which were added so you could keep Int64, float64, Boolean, and string dtypes with missing values without the coercion history. Every NaN in a float column coerces the type (integer → float64, boolean → object), and `isna()` catches NaN, None, and NaT at once while `==` never does.

## Deep reads

### Source 1: https://pandas.pydata.org/docs/user_guide/missing_data.html
**URL:** https://pandas.pydata.org/docs/user_guide/missing_data.html
- "Values considered 'missing'": pandas uses different sentinel values to represent a missing (also referred to as NA) depending on the data type.
- "numpy.nan for NumPy data types. The disadvantage of using NumPy data types is that the original data type will be coerced to np.float64 or object."
- `pd.Series([1, 2], dtype=np.int64).reindex([0, 1, 2])` → `0 1.0, 1 2.0, 2 NaN, dtype: float64`. Integer with NaN becomes float64 immediately.
- "NaT for NumPy np.datetime64, np.timedelta64, and PeriodDtype."
- "NA for StringDtype, Int64Dtype (and other bit widths), Float64Dtype (and other bit widths), BooleanDtype and ArrowDtype. These types will maintain the original data type of the data."
- `pd.Series([1, 2], dtype="Int64").reindex([0, 1, 2])` → `0 1, 1 2, 2 <NA>, dtype: Int64`. The nullable dtype keeps the column an integer.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="reindex([0, 1, 2]) adds a missing third value. With int64 the result is one float64 array 1.0, 2.0, NaN: the missing value is a special float inside the data. With Int64 the result is an int64 data array 1, 2 and an unused slot, plus a boolean mask False, False, True; the dtype stays Int64."><title>reindex([0, 1, 2]) adds a missing third value. With int64 the result is one float64 array 1.0, 2.0, NaN: the missing value is a special float inside the data. With Int64 the result is an int64 data array 1, 2 and an unused slot, plus a boolean mask False, False, True; the dtype stays Int64.</title><desc>NumPy dtypes mark a gap with a NaN inside the data, so ints turn into floats; Int64 keeps the ints and marks gaps in a separate mask.</desc>
<text class="s mono" x="20" y="22">.reindex([0, 1, 2]) adds a missing slot</text>
<text class="s mono" x="20" y="50">dtype=np.int64</text>
<text class="s mono wa" x="460" y="50" text-anchor="end">float64</text>
<rect class="bx" x="150" y="62" width="60" height="30"/>
<text class="mono" x="180" y="82.04" text-anchor="middle">1.0</text>
<rect class="bx" x="210" y="62" width="60" height="30"/>
<text class="mono" x="240" y="82.04" text-anchor="middle">2.0</text>
<rect class="bxw" x="270" y="62" width="60" height="30"/>
<text class="mono wa" x="300" y="82.04" text-anchor="middle">NaN</text>
<text class="s m" x="240" y="112" text-anchor="middle">sentinel: NaN is a float bit pattern</text>
<path class="gr" d="M20,128 H460"/>
<text class="s mono" x="20" y="152">dtype="Int64"</text>
<text class="s mono ok" x="460" y="152" text-anchor="end">Int64</text>
<text class="s m" x="140" y="184" text-anchor="end">data</text>
<rect class="bx" x="150" y="164" width="60" height="30"/>
<text class="mono" x="180" y="184.04" text-anchor="middle">1</text>
<rect class="bx" x="210" y="164" width="60" height="30"/>
<text class="mono" x="240" y="184.04" text-anchor="middle">2</text>
<rect class="bx dash" x="270" y="164" width="60" height="30"/>
<text class="mono m" x="300" y="184" text-anchor="middle">?</text>
<text class="s m" x="140" y="222" text-anchor="end">mask</text>
<rect class="bx" x="150" y="204" width="60" height="30"/>
<text class="s mono" x="180" y="223.32" text-anchor="middle">False</text>
<rect class="bx" x="210" y="204" width="60" height="30"/>
<text class="s mono" x="240" y="223.32" text-anchor="middle">False</text>
<rect class="bxo" x="270" y="204" width="60" height="30"/>
<text class="s mono ok" x="300" y="223.32" text-anchor="middle">True</text>
<text class="s m" x="340" y="184">slot ignored</text>
<text class="s ok" x="340" y="224">True = &lt;NA&gt;</text>
<text class="s m" x="240" y="258" text-anchor="middle">masked array: data + boolean mask</text>
</svg>
<figcaption>NumPy dtypes mark a gap with a NaN inside the data, so ints turn into floats; Int64 keeps the ints and marks gaps in a separate mask.</figcaption>
</figure>

- "To detect these missing value, use the isna() or notna() methods."
- "Note: isna() or notna() will also consider None a missing value."
- "Warning: Equality comparisons between np.nan, NaT, and NA do not act like None: None == None is True; np.nan == np.nan is False; pd.NaT == pd.NaT is False; pd.NA == pd.NA is <NA>."
- "Therefore, an equality comparison between a DataFrame or Series with one of these missing values does not provide the same information as isna() or notna()."

<figure class="dg">
<svg viewBox="0 0 480 284" role="img" aria-label="x equals x: None gives True, np.nan gives False, pd.NaT gives False, pd.NA gives NA. pd.isna gives True for all four. For a series 1.0, NaN, 3.0, comparing with np.nan gives False, False, False, but isna gives False, True, False."><title>x equals x: None gives True, np.nan gives False, pd.NaT gives False, pd.NA gives NA. pd.isna gives True for all four. For a series 1.0, NaN, 3.0, comparing with np.nan gives False, False, False, but isna gives False, True, False.</title><desc>== cannot find missing values; isna() finds all four kinds.</desc>
<text class="h" x="20" y="22">Equality vs isna()</text>
<rect class="bx" x="40" y="36" width="110" height="26"/>
<text class="s mono m" x="95" y="53.32" text-anchor="middle">x</text>
<rect class="bx" x="150" y="36" width="100" height="26"/>
<text class="s mono m" x="200" y="53.32" text-anchor="middle">x == x</text>
<rect class="bx" x="250" y="36" width="110" height="26"/>
<text class="s mono m" x="305" y="53.32" text-anchor="middle">pd.isna(x)</text>
<rect class="bx" x="40" y="62" width="110" height="26"/>
<text class="s mono" x="95" y="79.32" text-anchor="middle">None</text>
<rect class="bx" x="150" y="62" width="100" height="26"/>
<text class="s mono" x="200" y="79.32" text-anchor="middle">True</text>
<rect class="bxo" x="250" y="62" width="110" height="26"/>
<text class="s mono ok" x="305" y="79.32" text-anchor="middle">True</text>
<rect class="bx" x="40" y="88" width="110" height="26"/>
<text class="s mono" x="95" y="105.32" text-anchor="middle">np.nan</text>
<rect class="bxw" x="150" y="88" width="100" height="26"/>
<text class="s mono wa" x="200" y="105.32" text-anchor="middle">False</text>
<rect class="bxo" x="250" y="88" width="110" height="26"/>
<text class="s mono ok" x="305" y="105.32" text-anchor="middle">True</text>
<rect class="bx" x="40" y="114" width="110" height="26"/>
<text class="s mono" x="95" y="131.32" text-anchor="middle">pd.NaT</text>
<rect class="bxw" x="150" y="114" width="100" height="26"/>
<text class="s mono wa" x="200" y="131.32" text-anchor="middle">False</text>
<rect class="bxo" x="250" y="114" width="110" height="26"/>
<text class="s mono ok" x="305" y="131.32" text-anchor="middle">True</text>
<rect class="bx" x="40" y="140" width="110" height="26"/>
<text class="s mono" x="95" y="157.32" text-anchor="middle">pd.NA</text>
<rect class="bxw" x="150" y="140" width="100" height="26"/>
<text class="s mono wa" x="200" y="157.32" text-anchor="middle">&lt;NA&gt;</text>
<rect class="bxo" x="250" y="140" width="110" height="26"/>
<text class="s mono ok" x="305" y="157.32" text-anchor="middle">True</text>
<path class="gr" d="M20,180 H460"/>
<text class="s mono" x="20" y="202">s = [1.0, NaN, 3.0]</text>
<text class="s mono" x="140" y="233" text-anchor="end">s == np.nan</text>
<rect class="bx" x="150" y="214" width="62" height="28"/>
<text class="s mono" x="181" y="232.32" text-anchor="middle">False</text>
<rect class="bxw" x="212" y="214" width="62" height="28"/>
<text class="s mono wa" x="243" y="232.32" text-anchor="middle">False</text>
<rect class="bx" x="274" y="214" width="62" height="28"/>
<text class="s mono" x="305" y="232.32" text-anchor="middle">False</text>
<text class="s wa" x="344" y="233">misses the NaN</text>
<text class="s mono" x="140" y="269" text-anchor="end">s.isna()</text>
<rect class="bx" x="150" y="250" width="62" height="28"/>
<text class="s mono" x="181" y="268.32" text-anchor="middle">False</text>
<rect class="bxo" x="212" y="250" width="62" height="28"/>
<text class="s mono ok" x="243" y="268.32" text-anchor="middle">True</text>
<rect class="bx" x="274" y="250" width="62" height="28"/>
<text class="s mono" x="305" y="268.32" text-anchor="middle">False</text>
<text class="s ok" x="344" y="269">finds it</text>
</svg>
<figcaption>== cannot find missing values; isna() finds all four kinds.</figcaption>
</figure>

- NA semantics: "<NA> is a scalar (singleton) used to represent missing values for nullable dtypes. The goal of NA is to provide a 'missing' indicator that can be used consistently across data types (instead of np.nan, None or pd.NaT depending on the data type)."
- Propagation: `pd.NA + 1` is <NA>; `pd.NA ** 0` is 1; `pd.NA == 1` is <NA>. "In equality and comparison operations, NA also propagates. This deviates from the behaviour of np.nan, where comparisons with np.nan always return False."
- Kleene logic: `True | pd.NA` is True; `False | pd.NA` is <NA>; `False & pd.NA` is False. "For logical operations, NA follows the rules of the three-valued logic (or Kleene logic, similarly to R, SQL and Julia)."

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Kleene logic tables for pd.NA. OR: True with anything is True; False or NA is NA; NA or NA is NA. AND: False with anything is False; True and NA is NA; NA and NA is NA."><title>Kleene logic tables for pd.NA. OR: True with anything is True; False or NA is NA; NA or NA is NA. AND: False with anything is False; True and NA is NA; NA and NA is NA.</title><desc>NA stays NA only when the answer really depends on it: True | NA is True and False &amp; NA is False.</desc>
<text class="h" x="20" y="22">Three-valued (Kleene) logic</text>
<rect class="bx" x="14" y="40" width="54" height="30" rx="4"/>
<text class="mono" x="41" y="60.04" text-anchor="middle">|</text>
<rect class="bxa" x="68" y="40" width="54" height="30"/>
<text class="s mono ac" x="95" y="59.32" text-anchor="middle">True</text>
<rect class="bxa" x="14" y="70" width="54" height="30"/>
<text class="s mono ac" x="41" y="89.32" text-anchor="middle">True</text>
<rect class="bxa" x="122" y="40" width="54" height="30"/>
<text class="s mono ac" x="149" y="59.32" text-anchor="middle">False</text>
<rect class="bxa" x="14" y="100" width="54" height="30"/>
<text class="s mono ac" x="41" y="119.32" text-anchor="middle">False</text>
<rect class="bxa" x="176" y="40" width="54" height="30"/>
<text class="s mono ac" x="203" y="59.32" text-anchor="middle">NA</text>
<rect class="bxa" x="14" y="130" width="54" height="30"/>
<text class="s mono ac" x="41" y="149.32" text-anchor="middle">NA</text>
<rect class="bx" x="68" y="70" width="54" height="30"/>
<text class="s mono" x="95" y="89.32" text-anchor="middle">True</text>
<rect class="bx" x="122" y="70" width="54" height="30"/>
<text class="s mono" x="149" y="89.32" text-anchor="middle">True</text>
<rect class="bxo" x="176" y="70" width="54" height="30"/>
<text class="s mono ok" x="203" y="89.32" text-anchor="middle">True</text>
<rect class="bx" x="68" y="100" width="54" height="30"/>
<text class="s mono" x="95" y="119.32" text-anchor="middle">True</text>
<rect class="bx" x="122" y="100" width="54" height="30"/>
<text class="s mono" x="149" y="119.32" text-anchor="middle">False</text>
<rect class="bxw" x="176" y="100" width="54" height="30"/>
<text class="s mono wa" x="203" y="119.32" text-anchor="middle">NA</text>
<rect class="bxo" x="68" y="130" width="54" height="30"/>
<text class="s mono ok" x="95" y="149.32" text-anchor="middle">True</text>
<rect class="bxw" x="122" y="130" width="54" height="30"/>
<text class="s mono wa" x="149" y="149.32" text-anchor="middle">NA</text>
<rect class="bxw" x="176" y="130" width="54" height="30"/>
<text class="s mono wa" x="203" y="149.32" text-anchor="middle">NA</text>
<rect class="bx" x="250" y="40" width="54" height="30" rx="4"/>
<text class="mono" x="277" y="60.04" text-anchor="middle">&amp;</text>
<rect class="bxa" x="304" y="40" width="54" height="30"/>
<text class="s mono ac" x="331" y="59.32" text-anchor="middle">True</text>
<rect class="bxa" x="250" y="70" width="54" height="30"/>
<text class="s mono ac" x="277" y="89.32" text-anchor="middle">True</text>
<rect class="bxa" x="358" y="40" width="54" height="30"/>
<text class="s mono ac" x="385" y="59.32" text-anchor="middle">False</text>
<rect class="bxa" x="250" y="100" width="54" height="30"/>
<text class="s mono ac" x="277" y="119.32" text-anchor="middle">False</text>
<rect class="bxa" x="412" y="40" width="54" height="30"/>
<text class="s mono ac" x="439" y="59.32" text-anchor="middle">NA</text>
<rect class="bxa" x="250" y="130" width="54" height="30"/>
<text class="s mono ac" x="277" y="149.32" text-anchor="middle">NA</text>
<rect class="bx" x="304" y="70" width="54" height="30"/>
<text class="s mono" x="331" y="89.32" text-anchor="middle">True</text>
<rect class="bx" x="358" y="70" width="54" height="30"/>
<text class="s mono" x="385" y="89.32" text-anchor="middle">False</text>
<rect class="bxw" x="412" y="70" width="54" height="30"/>
<text class="s mono wa" x="439" y="89.32" text-anchor="middle">NA</text>
<rect class="bx" x="304" y="100" width="54" height="30"/>
<text class="s mono" x="331" y="119.32" text-anchor="middle">False</text>
<rect class="bx" x="358" y="100" width="54" height="30"/>
<text class="s mono" x="385" y="119.32" text-anchor="middle">False</text>
<rect class="bxo" x="412" y="100" width="54" height="30"/>
<text class="s mono ok" x="439" y="119.32" text-anchor="middle">False</text>
<rect class="bxw" x="304" y="130" width="54" height="30"/>
<text class="s mono wa" x="331" y="149.32" text-anchor="middle">NA</text>
<rect class="bxo" x="358" y="130" width="54" height="30"/>
<text class="s mono ok" x="385" y="149.32" text-anchor="middle">False</text>
<rect class="bxw" x="412" y="130" width="54" height="30"/>
<text class="s mono wa" x="439" y="149.32" text-anchor="middle">NA</text>
<text class="s ok" x="20" y="182">highlighted (decided): NA was an input but the</text>
<text class="s ok" x="20" y="198">answer is the same whatever NA stands for</text>
<text class="s wa" x="20" y="220">NA cells: the answer depends on the unknown</text>
</svg>
<figcaption>NA stays NA only when the answer really depends on it: True | NA is True and False &amp; NA is False.</figcaption>
</figure>

- `bool(pd.NA)` raises TypeError: "boolean value of NA is ambiguous".
- "pandas.NA implements NumPy's __array_ufunc__ protocol. Most ufuncs work with NA, and generally return NA."
- "If you have a DataFrame or Series using np.nan, DataFrame.convert_dtypes() and Series.convert_dtypes()... will convert your data to use the nullable data types supporting NA."
- "When summing data, NA values or empty data will be treated as zero." `pd.Series([np.nan]).sum()` → 0.0.
- "The default behavior differs from many NumPy reduction functions... pandas reductions such as Series.std() and DataFrame.std() skip missing values by default, while numpy.std() returns nan when the input contains nan values."

### Source 2: https://pandas.pydata.org/docs/user_guide/gotchas.html
**URL:** https://pandas.pydata.org/docs/user_guide/gotchas.html
- "Missing value representation for NumPy types": NA could have been (a) a masked array (data + boolean mask), or (b) a special sentinel value, bit pattern, or set of sentinel values.
- "The special value np.nan (Not-A-Number) was chosen as the NA value for NumPy types, and there are API functions like DataFrame.isna() and DataFrame.notna() which can be used across the dtypes to detect NA values."
- "However, this choice has a downside of coercing missing integer data as float types as shown in Support for integer NA."
- "NA type promotions for NumPy types": floating — no change; object — no change; integer — cast to float64; boolean — cast to object.
- "Support for integer NA": "In the absence of high performance NA support being built into NumPy from the ground up, the primary casualty is the ability to represent NAs in integer arrays."
- `dtype('float64')` after reindex: "This trade-off is made largely for memory and performance reasons, and also so that the resulting Series continues to be 'numeric'."
- "If you need to represent integers with possibly missing values, use one of the nullable-integer extension dtypes provided by pandas or pyarrow: Int8Dtype, Int16Dtype, Int32Dtype, Int64Dtype, ArrowDtype."
- "Why not make NumPy like R?": "Many people have suggested that NumPy should simply emulate the NA support present in the more domain-specific statistical programming language R." "R NA semantics are now available by using masked NumPy types such as Int64Dtype or PyArrow types (ArrowDtype)."

### Source 3: https://pandas.pydata.org/docs/whatsnew/v3.0.0.html
**URL:** https://pandas.pydata.org/docs/whatsnew/v3.0.0.html
- "Changed treatment of NaN values in pyarrow and numpy-nullable floating dtypes": "NaN in input gets converted to NA": `pd.Series([0, np.nan], dtype=pd.Float64Dtype())` → `0 0.0, 1 <NA>, dtype: Float64`.
- Pre-3.0 behaviour: "NaN produced by arithmetic (0/0) remained NaN": `ser / 0` → `0 NaN, 1 <NA>` — "the NaN value is not considered as missing" by isna().
- Post-3.0: `ser / 0` → `<NA>`, and isna() catches both. `with pd.option_context("future.distinguish_nan_and_na", True)` controls the transition period.
- `ser = pd.Series([1, np.nan], dtype=pd.Float64Dtype()); ser[1]` → `<NA>`. The scalar is NA, not NaN.

## The single fact
**pandas has three sentinels — np.nan for floats, NaT for dates, pd.NA for nullable dtypes — and np.nan is not equal to itself. Any missing data test must use isna(), never ==.**

## Source list
1. `pandas-missing-data.md` — the missing-data guide: the three sentinels, isna(), propagation, Kleene logic, coercion, interpolation
2. `pandas-gotchas.md` — NaN as the NumPy NA representation, integer NA coercion, "why not like R"
3. `pandas-whatsnew-3.md` — pandas 3.0 made arithmetic NaN → <NA> so isna() catches everything
