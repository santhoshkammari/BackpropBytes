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
- "To detect these missing value, use the isna() or notna() methods."
- "Note: isna() or notna() will also consider None a missing value."
- "Warning: Equality comparisons between np.nan, NaT, and NA do not act like None: None == None is True; np.nan == np.nan is False; pd.NaT == pd.NaT is False; pd.NA == pd.NA is <NA>."
- "Therefore, an equality comparison between a DataFrame or Series with one of these missing values does not provide the same information as isna() or notna()."
- NA semantics: "<NA> is a scalar (singleton) used to represent missing values for nullable dtypes. The goal of NA is to provide a 'missing' indicator that can be used consistently across data types (instead of np.nan, None or pd.NaT depending on the data type)."
- Propagation: `pd.NA + 1` is <NA>; `pd.NA ** 0` is 1; `pd.NA == 1` is <NA>. "In equality and comparison operations, NA also propagates. This deviates from the behaviour of np.nan, where comparisons with np.nan always return False."
- Kleene logic: `True | pd.NA` is True; `False | pd.NA` is <NA>; `False & pd.NA` is False. "For logical operations, NA follows the rules of the three-valued logic (or Kleene logic, similarly to R, SQL and Julia)."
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
