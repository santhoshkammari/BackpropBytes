# 153 — Missing Data — The Kind That Looks Like Data

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-27
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at
Missing data is not always an empty field. In a CSV file, the missing value can be a sentinel string — "Unknown", "-999", "???" — or a blank that NumPy converts to `np.nan`. In pandas, a column can hold three different blanks at once: `None`, `np.nan`, and `pd.NA`, and each one is a different object. The rule that breaks us is that `np.nan == np.nan` is `False`, so `df == np.nan` never finds the missing cells. The detection method that works for all of them is `isna()` — which returns True for NaN, None, and NaT in one call. The read-time cure is `read_csv(..., na_values=["Unknown", "-999", "???"])`, which turns sentinel strings into real NaN before any pipeline starts.

<figure class="dg">
<svg viewBox="0 0 460 352" role="img" aria-label="Five cells of one object column. Comparing with == np.nan gives False for all of them. isna() gives True for None, np.nan and pd.NA, but False for the string Unknown, until read_csv with na_values turns it into NaN."><title>Five cells of one object column. Comparing with == np.nan gives False for all of them. isna() gives True for None, np.nan and pd.NA, but False for the string Unknown, until read_csv with na_values turns it into NaN.</title><desc>== np.nan finds no blank at all; isna() finds the three real blanks, and na_values turns the sentinel string into one.</desc>
<defs><marker id="d152a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Which test finds the blanks?</text>
<text class="s m" x="100" y="50" text-anchor="middle">cell</text>
<text class="s m mono" x="250" y="50" text-anchor="middle">== np.nan</text>
<text class="s m mono" x="380" y="50" text-anchor="middle">isna()</text>
<rect class="bx" x="20" y="60" width="160" height="26" rx="4"/>
<text class="mono" x="100" y="78" text-anchor="middle">&#x27;x&#x27;</text>
<rect class="bxw" x="190" y="60" width="120" height="26" rx="4"/>
<text class="s" x="250" y="78" text-anchor="middle">False</text>
<rect class="bx" x="320" y="60" width="120" height="26" rx="4"/>
<text class="s" x="380" y="78" text-anchor="middle">False</text>
<rect class="bx" x="20" y="90" width="160" height="26" rx="4"/>
<text class="mono" x="100" y="108" text-anchor="middle">None</text>
<rect class="bxw" x="190" y="90" width="120" height="26" rx="4"/>
<text class="s" x="250" y="108" text-anchor="middle">False</text>
<rect class="bxo" x="320" y="90" width="120" height="26" rx="4"/>
<text class="s" x="380" y="108" text-anchor="middle">True</text>
<rect class="bx" x="20" y="120" width="160" height="26" rx="4"/>
<text class="mono" x="100" y="138" text-anchor="middle">np.nan</text>
<rect class="bxw" x="190" y="120" width="120" height="26" rx="4"/>
<text class="s" x="250" y="138" text-anchor="middle">False</text>
<rect class="bxo" x="320" y="120" width="120" height="26" rx="4"/>
<text class="s" x="380" y="138" text-anchor="middle">True</text>
<rect class="bx" x="20" y="150" width="160" height="26" rx="4"/>
<text class="mono" x="100" y="168" text-anchor="middle">pd.NA</text>
<rect class="bxw" x="190" y="150" width="120" height="26" rx="4"/>
<text class="s" x="250" y="168" text-anchor="middle">False</text>
<rect class="bxo" x="320" y="150" width="120" height="26" rx="4"/>
<text class="s" x="380" y="168" text-anchor="middle">True</text>
<rect class="bx" x="20" y="180" width="160" height="26" rx="4"/>
<text class="mono" x="100" y="198" text-anchor="middle">&#x27;Unknown&#x27;</text>
<rect class="bxw" x="190" y="180" width="120" height="26" rx="4"/>
<text class="s" x="250" y="198" text-anchor="middle">False</text>
<rect class="bx" x="320" y="180" width="120" height="26" rx="4"/>
<text class="s" x="380" y="198" text-anchor="middle">False</text>
<path class="la" d="M100,208 V254" marker-end="url(#d152a)"/>
<text class="s ac" x="112" y="236">fix it at read time</text>
<rect class="bxa" x="20" y="258" width="420" height="34" rx="4"/>
<text class="s mono" x="30" y="280">read_csv(f, na_values=[&#x27;Unknown&#x27;,&#x27;-999&#x27;,&#x27;???&#x27;])</text>
<text class="s" x="20" y="314">&#x27;Unknown&#x27; becomes NaN, so isna() finds it</text>
<text class="s wa" x="20" y="338">NaN == NaN is False, so == finds nothing</text>
</svg>
<figcaption>== np.nan finds no blank at all; isna() finds the three real blanks, and na_values turns the sentinel string into one.</figcaption>
</figure>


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

<figure class="dg">
<svg viewBox="0 0 460 310" role="img" aria-label="Assigning None to a float64 column stores NaN, np.nan to a datetime column stores NaT, None to a bool pyarrow column stores NA, and None to an object column stays None."><title>Assigning None to a float64 column stores NaN, np.nan to a datetime column stores NaT, None to a bool pyarrow column stores NA, and None to an object column stays None.</title><desc>The same blank becomes NaN, NaT or NA by dtype; only object keeps the exact value you gave.</desc>
<defs><marker id="d152b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Assign a blank: the dtype picks the sentinel</text>
<rect class="bx" x="20" y="40" width="150" height="44" rx="4"/>
<text class="mono" x="95" y="67" text-anchor="middle">float64</text>
<path class="ln" d="M170,62 H296" marker-end="url(#d152b)"/>
<text class="s mono" x="233" y="55" text-anchor="middle">= None</text>
<rect class="bxa" x="298" y="40" width="142" height="44" rx="4"/>
<text class="mono" x="369" y="59" text-anchor="middle">NaN</text>
<text class="s m" x="369" y="76" text-anchor="middle">np.nan</text>
<rect class="bx" x="20" y="96" width="150" height="44" rx="4"/>
<text class="mono" x="95" y="123" text-anchor="middle">datetime64[us]</text>
<path class="ln" d="M170,118 H296" marker-end="url(#d152b)"/>
<text class="s mono" x="233" y="111" text-anchor="middle">= np.nan</text>
<rect class="bxa" x="298" y="96" width="142" height="44" rx="4"/>
<text class="mono" x="369" y="115" text-anchor="middle">NaT</text>
<text class="s m" x="369" y="132" text-anchor="middle">pd.NaT</text>
<rect class="bx" x="20" y="152" width="150" height="44" rx="4"/>
<text class="mono" x="95" y="179" text-anchor="middle">bool[pyarrow]</text>
<path class="ln" d="M170,174 H296" marker-end="url(#d152b)"/>
<text class="s mono" x="233" y="167" text-anchor="middle">= None</text>
<rect class="bxa" x="298" y="152" width="142" height="44" rx="4"/>
<text class="mono" x="369" y="171" text-anchor="middle">&lt;NA&gt;</text>
<text class="s m" x="369" y="188" text-anchor="middle">pd.NA</text>
<rect class="bx" x="20" y="208" width="150" height="44" rx="4"/>
<text class="mono" x="95" y="235" text-anchor="middle">object</text>
<path class="ln" d="M170,230 H296" marker-end="url(#d152b)"/>
<text class="s mono" x="233" y="223" text-anchor="middle">= None</text>
<rect class="bxw" x="298" y="208" width="142" height="44" rx="4"/>
<text class="mono" x="369" y="227" text-anchor="middle">None</text>
<text class="s m" x="369" y="244" text-anchor="middle">kept as given</text>
<text class="s wa" x="20" y="278">object keeps what you put in: None, nan, NA</text>
<text class="s ok" x="20" y="298">isna() is True for every one of them</text>
</svg>
<figcaption>The same blank becomes NaN, NaT or NA by dtype; only object keeps the exact value you gave.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 440 304" role="img" aria-label="An int64 Series with index a to e, values 1 to 5, reindexed to a, b, c, f, u becomes float64 with NaN in the new rows. The same reindex on an Int64 column keeps integers and shows NA."><title>An int64 Series with index a to e, values 1 to 5, reindexed to a, b, c, f, u becomes float64 with NaN in the new rows. The same reindex on an Int64 column keeps integers and shows NA.</title><desc>NumPy int64 has no blank, so a missing row turns the column into float64; nullable Int64 stays integer.</desc>
<defs><marker id="d152c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Integer column meets a missing row</text>
<text class="mono" x="20" y="70">int64</text>
<text class="s m" x="138" y="44" text-anchor="middle">a</text>
<rect class="bx" x="110" y="50" width="56" height="30" rx="0"/>
<text class="mono" x="138" y="70" text-anchor="middle">1</text>
<text class="s m" x="194" y="44" text-anchor="middle">b</text>
<rect class="bx" x="166" y="50" width="56" height="30" rx="0"/>
<text class="mono" x="194" y="70" text-anchor="middle">2</text>
<text class="s m" x="250" y="44" text-anchor="middle">c</text>
<rect class="bx" x="222" y="50" width="56" height="30" rx="0"/>
<text class="mono" x="250" y="70" text-anchor="middle">3</text>
<text class="s m" x="306" y="44" text-anchor="middle">d</text>
<rect class="bx" x="278" y="50" width="56" height="30" rx="0"/>
<text class="mono" x="306" y="70" text-anchor="middle">4</text>
<text class="s m" x="362" y="44" text-anchor="middle">e</text>
<rect class="bx" x="334" y="50" width="56" height="30" rx="0"/>
<text class="mono" x="362" y="70" text-anchor="middle">5</text>
<path class="ln" d="M138,82 V110" marker-end="url(#d152c)"/>
<text class="s mono" x="150" y="102">reindex([&#x27;a&#x27;,&#x27;b&#x27;,&#x27;c&#x27;,&#x27;f&#x27;,&#x27;u&#x27;])</text>
<text class="mono" x="20" y="158">float64</text>
<text class="s m" x="138" y="132" text-anchor="middle">a</text>
<rect class="bx" x="110" y="138" width="56" height="30" rx="0"/>
<text class="mono" x="138" y="158" text-anchor="middle">1.0</text>
<text class="s m" x="194" y="132" text-anchor="middle">b</text>
<rect class="bx" x="166" y="138" width="56" height="30" rx="0"/>
<text class="mono" x="194" y="158" text-anchor="middle">2.0</text>
<text class="s m" x="250" y="132" text-anchor="middle">c</text>
<rect class="bx" x="222" y="138" width="56" height="30" rx="0"/>
<text class="mono" x="250" y="158" text-anchor="middle">3.0</text>
<text class="s m" x="306" y="132" text-anchor="middle">f</text>
<rect class="bxw" x="278" y="138" width="56" height="30" rx="0"/>
<text class="mono" x="306" y="158" text-anchor="middle">NaN</text>
<text class="s m" x="362" y="132" text-anchor="middle">u</text>
<rect class="bxw" x="334" y="138" width="56" height="30" rx="0"/>
<text class="mono" x="362" y="158" text-anchor="middle">NaN</text>
<text class="s wa" x="110" y="188">ints became floats: NaN is a float</text>
<text class="s m" x="110" y="216">same reindex on an Int64 column:</text>
<text class="mono" x="20" y="262">Int64</text>
<text class="s m" x="138" y="236" text-anchor="middle">a</text>
<rect class="bx" x="110" y="242" width="56" height="30" rx="0"/>
<text class="mono" x="138" y="262" text-anchor="middle">1</text>
<text class="s m" x="194" y="236" text-anchor="middle">b</text>
<rect class="bx" x="166" y="242" width="56" height="30" rx="0"/>
<text class="mono" x="194" y="262" text-anchor="middle">2</text>
<text class="s m" x="250" y="236" text-anchor="middle">c</text>
<rect class="bx" x="222" y="242" width="56" height="30" rx="0"/>
<text class="mono" x="250" y="262" text-anchor="middle">3</text>
<text class="s m" x="306" y="236" text-anchor="middle">f</text>
<rect class="bxo" x="278" y="242" width="56" height="30" rx="0"/>
<text class="mono" x="306" y="262" text-anchor="middle">&lt;NA&gt;</text>
<text class="s m" x="362" y="236" text-anchor="middle">u</text>
<rect class="bxo" x="334" y="242" width="56" height="30" rx="0"/>
<text class="mono" x="362" y="262" text-anchor="middle">&lt;NA&gt;</text>
<text class="s ok" x="110" y="292">stays integer; the blank is &lt;NA&gt;</text>
</svg>
<figcaption>NumPy int64 has no blank, so a missing row turns the column into float64; nullable Int64 stays integer.</figcaption>
</figure>

- NaN self-inequality warning: "np.nan == np.nan is False".

## The single fact
**The data that looks like data is a sentinel value in a file, and the empty field that becomes np.nan. `isna()` detects them all; `read_csv(..., na_values=[...])` catches sentinel strings at read time; `==` never catches a NaN.**

## Source list
1. `jonathansoma.md` — class notes: 'Unknown', '-999', '???'; read_csv na_values; isnull/notnull; str.contains na=False
2. `pandas-objects.md` — pandas 3.1.0 docs: 'for object types, pandas will use the value given' (None/np.nan/pd.NA)
3. `pandas-gotchas.md` — pandas 3.1.0 docs: np.nan as the NumPy NA representation, integer coercion, NaN self-inequality
