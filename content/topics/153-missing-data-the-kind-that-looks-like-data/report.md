# 153 — Missing Data — The Kind That Looks Like Data

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-27
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at
Missing data is not always an empty field. In a CSV file, the missing value can be a sentinel string — "Unknown", "-999", "???" — or a blank that NumPy converts to `np.nan`. In pandas, a column can hold three different blanks at once: `None`, `np.nan`, and `pd.NA`, and each one is a different object. The rule that breaks us is that `np.nan == np.nan` is `False`, so `df == np.nan` never finds the missing cells. The detection method that works for all of them is `isna()` — which returns True for NaN, None, and NaT in one call. The read-time cure is `read_csv(..., na_values=["Unknown", "-999", "???"])`, which turns sentinel strings into real NaN before any pipeline starts.

## Deep reads

### Source 1: https://jonathansoma.com/lede/foundations-2017/classes/more-pandas/class-notes/
**URL:** https://jonathansoma.com/lede/foundations-2017/classes/more-pandas/class-notes/
- "Missing data has a lot of names! NaN is the official pandas name for it, but we can also call it na or nan or null` or just '../missing'."
- "Sometimes the missing data isn't empty, though, it's 'Unknown' or '-999' or '???'. You can tell pandas to replace this data with NaN when reading it in."
- "df = pd.read_csv('my-file.csv', na_values=['Unknown', '-999', '???'])"
- "Make sure it is always a list. If it isn't a list, it won't work."
- "To find something that's NaN, you do not type == 'NaN' - that's a string! NaN is a special value, so it gets special ways for find it."
- "Filter a column to show NaN values: df['colname'].isnull()"
- "Find a column to show values that are NOT NaN: df['colname'].notnull()"
- "Getting rid of NaN values with .dropna()": "For a DataFrame... use .dropna() with a subset."
- "Counting NaN values with value_counts(): By default, value_counts() ignores missing data."
- "Replacing NaN values with other values... You can fill in missing values with fillna. It does NOT save it back to the dataframe, though!"
- "Avoiding errors with .str.contains and missing data: By default, .str.contains gives you True for a match, False for not a match, and NaN for an NaN value. That NaN will screw things up if you're trying to filter rows! To prevent this trouble, add na=False."

### Source 2: https://pandas.pydata.org/docs/user_guide/missing_data.html
**URL:** https://pandas.pydata.org/docs/user_guide/missing_data.html
- "You can insert missing values by simply assigning to a Series or DataFrame. The missing value sentinel used will be chosen based on the dtype."
- Assigning to a float Series: `ser.loc[0] = None` → `0 NaN, 1 2.0, 2 3.0, dtype: float64`. None becomes NaN.
- Assigning to a datetime Series: `ser.iloc[0] = np.nan` → `0 NaT, 1 2021-01-01, dtype: datetime64[us]`. np.nan becomes NaT.
- Assigning to a boolean[pyarrow] Series: `ser.iloc[0] = None` → `0 <NA>, 1 False, dtype: bool[pyarrow]`. None becomes NA.
- "For object types, pandas will use the value given": `s.loc[0] = None` → `0 None`; `s.loc[1] = np.nan` → `0 NaN, 2 c`.
- An object column can therefore hold three blanks at once: None, np.nan, and pd.NA.
- "Note: isna() or notna() will also consider None a missing value."
- "NA is a scalar (singleton) used to represent missing values for nullable dtypes... instead of np.nan, None or pd.NaT depending on the data type."

### Source 3: https://pandas.pydata.org/docs/user_guide/gotchas.html
**URL:** https://pandas.pydata.org/docs/user_guide/gotchas.html
- "Missing value representation for NumPy types":
- "For lack of NA (missing) support from the ground up in NumPy and Python in general, NA could have been represented with: a masked array solution... or a special sentinel value, bit pattern, or set of sentinel values to denote NA across the dtypes."
- "The special value np.nan (Not-A-Number) was chosen as the NA value for NumPy types, and there are API functions like DataFrame.isna() and DataFrame.notna() which can be used across the dtypes to detect NA values."
- "However, this choice has a downside of coercing missing integer data as float types as shown in Support for integer NA."
- "NA type promotions for NumPy types": integer − cast to float64; boolean − cast to object.
- "Support for integer NA": "In the absence of high performance NA support being built into NumPy from the ground up, the primary casualty is the ability to represent NAs in integer arrays."
- `s2 = s.reindex(["a", "b", "c", "f", "u"])` → `dtype: float64` with NaN rows. "This trade-off is made largely for memory and performance reasons, and also so that the resulting Series continues to be 'numeric'."
- "If you need to represent integers with possibly missing values, use one of the nullable-integer extension dtypes provided by pandas or pyarrow: Int8Dtype, Int16Dtype, Int32Dtype, Int64Dtype, ArrowDtype."
- NaN self-inequality warning: "np.nan == np.nan is False".

## The single fact
**The data that looks like data is a sentinel value in a file, and the empty field that becomes np.nan. `isna()` detects them all; `read_csv(..., na_values=[...])` catches sentinel strings at read time; `==` never catches a NaN.**

## Source list
1. `jonathansoma.md` — class notes: 'Unknown', '-999', '???'; read_csv na_values; isnull/notnull; str.contains na=False
2. `pandas-objects.md` — pandas 3.1.0 docs: 'for object types, pandas will use the value given' (None/np.nan/pd.NA)
3. `pandas-gotchas.md` — pandas 3.1.0 docs: np.nan as the NumPy NA representation, integer coercion, NaN self-inequality
