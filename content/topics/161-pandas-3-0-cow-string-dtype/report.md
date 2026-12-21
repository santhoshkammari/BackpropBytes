# 161 — ⊕ pandas 3.0 (Jan 2026) — Copy-on-Write the only mode; default string dtype (Arrow-backed)

**Part:** Python & Scientific Computing > pandas & DataFrames > Lineage: pandas internals and beyond > Copy-on-Write and the Future
**Status:** done
**Started:** 2026-10-30
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The pandas 3.0.0 release, shipped January 21, 2026, is the culmination of the "Copy-on-Write and the Future" lineage. Item 159/160 covered pandas 2.0's *optional* PyArrow-backed dtypes (Arrow-backed columns); item 161 is the major release where two long-debated changes become non-negotiable defaults: **Copy-on-Write (CoW) becomes the default and the only mode**, and **a dedicated Arrow-backed `str` dtype is inferred by default instead of NumPy `object`**. This parent node covers the whole release and its supporting changes (datetime/timedelta resolution inference, `zoneinfo` timezone default, `pd.col()` expressions, Arrow PyCapsule interface, and the new 3-stage deprecation policy), and how users are told to upgrade. Its only child (162) drills into the CoW mechanics; this report treats CoW at the "why it's the only mode and what it means for the API" level and gives the string dtype and the rest of the release their due space.

## Deep reads

### Source 1: pandas 3.0.0 whatsnew — the authoritative release record
**URL:** https://pandas.pydata.org/docs/whatsnew/v3.0.0.html

This is the official, complete record of what pandas 3.0.0 changed. It is the primary source for the release date and every headline section.

- **Release date and upgrade guidance:** the page is "What's new in 3.0.0 (January 21, 2026)". It opens with "The pandas 3.0 release removed a lot of functionality that was deprecated in previous releases (see ... for an overview). It is recommended to first upgrade to pandas 2.3 and to ensure your code is working without warnings, before upgrading to pandas 3.0" (https://pandas.pydata.org/docs/whatsnew/v3.0.0.html).
- **Dedicated string data type by default:** historically string columns were NumPy `object`; "a dedicated string data type is enabled by default (backed by PyArrow under the hood, if installed, otherwise falling back to being backed by NumPy `object`-dtype)" (https://pandas.pydata.org/docs/whatsnew/v3.0.0.html#dedicated-string-data-type-by-default). The three defining traits: "Inferred by default for string data (instead of object dtype)"; "The `str` dtype can only hold strings (or missing values), in contrast to `object` dtype. (setitem with non string fails)"; and "The missing value sentinel is always `NaN` (`np.nan`) and follows the same missing value semantics as the other default dtypes". The breaking consequences are "when checking for the `.dtype` being object dtype or checking the exact missing value sentinel". The design doc is [PDEP-14](https://pandas.pydata.org/pdeps/0014-string-dtype.html) (https://pandas.pydata.org/docs/whatsnew/v3.0.0.html).

<figure class="dg">
<svg viewBox="0 0 460 322" role="img" aria-label="A Series of a, b, None is inferred as the str dtype, not object. If pyarrow is installed the data use Arrow storage; if not, the str dtype falls back to object storage. Either way it holds only strings, the blank is NaN, and setting 2.5 raises TypeError."><title>A Series of a, b, None is inferred as the str dtype, not object. If pyarrow is installed the data use Arrow storage; if not, the str dtype falls back to object storage. Either way it holds only strings, the blank is NaN, and setting 2.5 raises TypeError.</title><desc>The dtype is str in both cases; pyarrow only decides the storage under it, which is why the blog says to install it.</desc>
<defs><marker id="d160a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d160a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d160a3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">A new string column in pandas 3.0</text>
<rect class="bx" x="110" y="36" width="240" height="34" rx="4"/>
<text class="s mono" x="230" y="58" text-anchor="middle">pd.Series([&quot;a&quot;, &quot;b&quot;, None])</text>
<path class="la" d="M230,70 V88" marker-end="url(#d160a2)"/>
<text class="s m" x="240" y="84">inferred</text>
<rect class="bxa" x="110" y="92" width="240" height="34" rx="4"/>
<text x="230" y="114" text-anchor="middle">dtype: str (not object)</text>
<path class="ln" d="M230,126 V144" marker-end="url(#d160a1)"/>
<rect class="bx" x="110" y="148" width="240" height="34" rx="4"/>
<text x="230" y="170" text-anchor="middle">pyarrow installed?</text>
<path class="lo" d="M170,182 L118,216" marker-end="url(#d160a3)"/>
<text class="s ok" x="128" y="204" text-anchor="end">yes</text>
<path class="ln" d="M290,182 L342,216" marker-end="url(#d160a1)"/>
<text class="s m" x="332" y="204">no</text>
<rect class="bxo" x="20" y="220" width="190" height="44" rx="4"/>
<text x="115" y="239" text-anchor="middle">Arrow storage</text>
<text class="s ok" x="115" y="256" text-anchor="middle">the speed-up</text>
<rect class="bxw" x="250" y="220" width="190" height="44" rx="4"/>
<text x="345" y="239" text-anchor="middle">object storage</text>
<text class="s m" x="345" y="256" text-anchor="middle">fallback</text>
<text class="s" x="20" y="290">either way: only strings, blank = NaN</text>
<text class="s wa" x="20" y="310">ser[1] = 2.5 raises TypeError</text>
</svg>
<figcaption>The dtype is str in both cases; pyarrow only decides the storage under it, which is why the blog says to install it.</figcaption>
</figure>

- **Consistent copy/view behaviour with Copy-on-Write:** two rules — "The result of *any* indexing operation (subsetting a DataFrame or Series in any way, i.e. including accessing a DataFrame column as a Series) or any method returning a new DataFrame or Series, always *behaves as if* it were a copy in terms of user API" and "if you want to modify an object (DataFrame or Series), the only way to do this is to directly modify that object itself" (https://pandas.pydata.org/docs/whatsnew/v3.0.0.html#consistent-copy-view-behaviour-with-copy-on-write). Consequence: "'chained assignment' (updating a DataFrame with multiple setitem steps) will stop working. Because this now consistently never works, the `SettingWithCopyWarning` is removed, and defensive `.copy()` calls to silence the warning are no longer needed". The performance rationale: "A secondary goal is to improve performance by avoiding unnecessary copies ... under the hood pandas will use views as much as possible, and only copy when needed to guarantee the 'behaves as a copy' behaviour (this is the actual 'copy-on-write' mechanism used as an implementation detail)". The design doc is [PDEP-7](https://pandas.pydata.org/pdeps/0007-copy-on-write.html). And crucially for "the only mode": "Setting the option `mode.copy_on_write` no longer has any impact. The option is deprecated and will be removed in pandas 4.0" (https://pandas.pydata.org/docs/whatsnew/v3.0.0.html).
- **`pd.col()` syntax:** "This release introduces `col()` to refer to a DataFrame column by name and build up expressions", a simplified syntax for `DataFrame.assign`; the expression object "supports all standard operators (like `+`, `-`, `*`, `/`, etc.) and all Series methods and namespaces"; "It is expected that the support for `pd.col()` will be expanded to more methods in future releases" (https://pandas.pydata.org/docs/whatsnew/v3.0.0.html#initial-support-for-pd-col-syntax-to-create-expressions).
- **Arrow PyCapsule Interface:** "DataFrame and Series now support the Arrow PyCapsule Interface for both export and import of data ... The dedicated `DataFrame.from_arrow()` and `Series.from_arrow()` methods are added ... For export, the DataFrame and Series implement the C stream interface (`__arrow_c_stream__`) method. Those methods currently rely on `pyarrow`" (https://pandas.pydata.org/docs/whatsnew/v3.0.0.html#support-for-the-arrow-pycapsule-interface).
- **Updated deprecation policy (PDEP-17):** "a new 3-stage policy: using `DeprecationWarning` initially, then switching to `FutureWarning` for broader visibility in the last minor version before the next major release, and then removal of the deprecated functionality in the major release"; base class `pandas.errors.PandasChangeWarning` with `Pandas4Warning`, `Pandas5Warning`, and `PandasPendingDeprecationWarning` subclasses (https://pandas.pydata.org/docs/whatsnew/v3.0.0.html#updated-deprecation-policy).

<figure class="dg">
<svg viewBox="0 0 460 296" role="img" aria-label="PDEP-17 deprecation policy: first a DeprecationWarning, then a FutureWarning in the last minor version before the next major, then removal in the major release. Pandas4Warning marks removal in 4.0 and Pandas5Warning removal in 5.0; both share the base class PandasChangeWarning."><title>PDEP-17 deprecation policy: first a DeprecationWarning, then a FutureWarning in the last minor version before the next major, then removal in the major release. Pandas4Warning marks removal in 4.0 and Pandas5Warning removal in 5.0; both share the base class PandasChangeWarning.</title><desc>A deprecated feature gets louder before it goes: quiet warning, loud warning, then gone in the next major version.</desc>
<defs><marker id="d160c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">PDEP-17: three stages to remove a feature</text>
<rect class="bxa" x="20" y="40" width="180" height="40" rx="4"/>
<text class="s mono" x="110" y="65" text-anchor="middle">DeprecationWarning</text>
<text class="s" x="216" y="65">stage 1: when deprecated</text>
<path class="ln" d="M110,80 V102" marker-end="url(#d160c)"/>
<rect class="bxa" x="20" y="104" width="180" height="40" rx="4"/>
<text class="s mono" x="110" y="129" text-anchor="middle">FutureWarning</text>
<text class="s" x="216" y="122">stage 2: last minor</text>
<text class="s m" x="216" y="138">before the next major</text>
<path class="ln" d="M110,144 V166" marker-end="url(#d160c)"/>
<rect class="bxw" x="20" y="168" width="180" height="40" rx="4"/>
<text class="s mono" x="110" y="193" text-anchor="middle">removed</text>
<text class="s" x="216" y="193">stage 3: the major release</text>
<text class="s mono" x="20" y="240">Pandas4Warning: removal in 4.0</text>
<text class="s mono" x="20" y="260">Pandas5Warning: removal in 5.0</text>
<text class="s m" x="20" y="284">all share the base PandasChangeWarning</text>
</svg>
<figcaption>A deprecated feature gets louder before it goes: quiet warning, loud warning, then gone in the next major version.</figcaption>
</figure>

- **Datetime/timedelta resolution inference:** previously "always ... nanosecond resolution (or raised an out-of-bounds error)"; now "performs inference on the appropriate resolution (a.k.a. `unit`)". Rules: string parsing "default is microseconds, falling back to nanoseconds when the precision of the string requires it"; stdlib `datetime` objects preserve resolution (microseconds); `np.datetime64`/`np.timedelta64` retain the unit "capped to the supported range of seconds to nanoseconds" (https://pandas.pydata.org/docs/whatsnew/v3.0.0.html#datetime-timedelta-resolution-inference).

<figure class="dg">
<svg viewBox="0 0 460 314" role="img" aria-label="In pandas 3.0 a date string gives microseconds, a string with nine fraction digits gives nanoseconds, a Python datetime gives microseconds, numpy datetime64 in ms stays ms, and numpy datetime64 in days is capped to seconds. pandas 2.x always used nanoseconds."><title>In pandas 3.0 a date string gives microseconds, a string with nine fraction digits gives nanoseconds, a Python datetime gives microseconds, numpy datetime64 in ms stays ms, and numpy datetime64 in days is capped to seconds. pandas 2.x always used nanoseconds.</title><desc>The unit now follows the input: microseconds by default, finer only when the input needs it.</desc>
<defs><marker id="d160d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">3.0 picks the time unit from the input</text>
<rect class="bx" x="20" y="40" width="230" height="34" rx="4"/>
<text class="s mono" x="135" y="62" text-anchor="middle">&quot;2026-01-21 10:00&quot;</text>
<path class="ln" d="M250,57 H296" marker-end="url(#d160d)"/>
<rect class="bxa" x="300" y="40" width="140" height="34" rx="4"/>
<text class="s mono" x="370" y="62" text-anchor="middle">datetime64[us]</text>
<rect class="bx" x="20" y="84" width="230" height="34" rx="4"/>
<text class="s mono" x="135" y="106" text-anchor="middle">&quot;…10:00:00.123456789&quot;</text>
<path class="ln" d="M250,101 H296" marker-end="url(#d160d)"/>
<rect class="bxa" x="300" y="84" width="140" height="34" rx="4"/>
<text class="s mono" x="370" y="106" text-anchor="middle">datetime64[ns]</text>
<rect class="bx" x="20" y="128" width="230" height="34" rx="4"/>
<text class="s mono" x="135" y="150" text-anchor="middle">datetime.datetime</text>
<path class="ln" d="M250,145 H296" marker-end="url(#d160d)"/>
<rect class="bxa" x="300" y="128" width="140" height="34" rx="4"/>
<text class="s mono" x="370" y="150" text-anchor="middle">datetime64[us]</text>
<rect class="bx" x="20" y="172" width="230" height="34" rx="4"/>
<text class="s mono" x="135" y="194" text-anchor="middle">np.datetime64 [ms]</text>
<path class="ln" d="M250,189 H296" marker-end="url(#d160d)"/>
<rect class="bxa" x="300" y="172" width="140" height="34" rx="4"/>
<text class="s mono" x="370" y="194" text-anchor="middle">datetime64[ms]</text>
<rect class="bx" x="20" y="216" width="230" height="34" rx="4"/>
<text class="s mono" x="135" y="238" text-anchor="middle">np.datetime64 [D]</text>
<path class="ln" d="M250,233 H296" marker-end="url(#d160d)"/>
<rect class="bxw" x="300" y="216" width="140" height="34" rx="4"/>
<text class="s mono" x="370" y="238" text-anchor="middle">datetime64[s]</text>
<text class="s m" x="20" y="282">D is coarser than s, so it is capped to s</text>
<text class="s wa" x="20" y="302">2.x: always datetime64[ns]</text>
</svg>
<figcaption>The unit now follows the input: microseconds by default, finer only when the input needs it.</figcaption>
</figure>

- **Time zones: `zoneinfo` instead of `pytz` by default:** "pandas now uses `zoneinfo` from the standard library (or `datetime.timezone` for fixed offsets) as the default timezone representation"; "pytz timezone objects are still supported when passed directly, but they will no longer be returned by default from string inputs" (https://pandas.pydata.org/docs/whatsnew/v3.0.0.html#time-zones-are-now-represented-by-standard-library-zoneinfo-instead-of-pytz-by-default).
- **Supported versions:** "pandas 3.0.0 supports Python 3.11 and higher"; required dependency `numpy` 1.26.0; optional `pyarrow` 13.0.0 (https://pandas.pydata.org/docs/whatsnew/v3.0.0.html).

### Source 2: pandas 3.0 community blog — the official announcement
**URL:** https://pandas.pydata.org/community/blog/pandas-3.0.html

The human-facing announcement, naming the two most significant breaking changes and giving the upgrade path.

- Framing: "We're excited to announce the release of pandas 3.0.0. This major long-awaited release brings significant improvements to pandas, but also features some potentially breaking changes" (https://pandas.pydata.org/community/blog/pandas-3.0.html).
- Four highlights, the two most significant being the string dtype and CoW: "Dedicated string data type by default: string columns are now inferred as the new `str` dtype instead of `object`, providing better performance and type safety"; "Consistent copy/view behaviour with Copy-on-Write (CoW) (a.k.a. getting rid of the `SettingWithCopyWarning`)"; plus "New default resolution for datetime-like data: no longer defaulting to nanoseconds, but generally microseconds (or the resolution of the input)" and "New `pd.col()` syntax" (https://pandas.pydata.org/community/blog/pandas-3.0.html#highlights-of-pandas-30).
- Upgrade: "It is recommended to first upgrade to pandas 2.3 and to ensure your code is working without warnings, before upgrading to pandas 3.0. Further, ... The two most significant changes are the new string dtype and the copy/view behaviour changes, detailed below" (https://pandas.pydata.org/community/blog/pandas-3.0.html#upgrading-to-pandas-30).
- String dtype + pyarrow: "Starting with pandas 3.0, string columns are automatically inferred as `str` dtype instead of the numpy `object` (which can store any Python object)" and "This new data type will use the `pyarrow` library under the hood, if installed, to provide the performance improvements. Therefore we strongly recommend to install `pyarrow` alongside pandas (but `pyarrow` is not a required dependency installed by default)" (https://pandas.pydata.org/community/blog/pandas-3.0.html#1-dedicated-string-data-type-by-default).
- CoW "only mode": "Copy-on-Write is now the default and only mode in pandas 3.0. This makes behavior more consistent and predictable, and avoids a lot of defensive copying (improving performance), but requires updates to certain coding patterns. The most impactfull change is that **chained assignment will no longer work**" (https://pandas.pydata.org/community/blog/pandas-3.0.html#2-consistent-copyview-behaviour-with-copy-on-write-cow).

<figure class="dg">
<svg viewBox="0 0 460 288" role="img" aria-label="Chained assignment df foo, then a mask, equals 100: df foo acts as a copy, so only that temporary changes, df stays the same and pandas warns ChainedAssignmentError. df.loc with the mask and foo equals 100 sets the values on df itself in one step."><title>Chained assignment df foo, then a mask, equals 100: df foo acts as a copy, so only that temporary changes, df stays the same and pandas warns ChainedAssignmentError. df.loc with the mask and foo equals 100 sets the values on df itself in one step.</title><desc>Two setitem steps change only a temporary copy; one .loc step changes df.</desc>
<defs><marker id="d160b1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d160b2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Chained assignment in 3.0</text>
<text class="s mono" x="20" y="46">df[&#x27;foo&#x27;][df[&#x27;bar&#x27;] &gt; 5] = 100</text>
<rect class="bx" x="20" y="60" width="80" height="34" rx="4"/>
<text class="mono" x="60" y="82" text-anchor="middle">df</text>
<path class="ln" d="M100,77 H136" marker-end="url(#d160b1)"/>
<rect class="bxw" x="140" y="60" width="140" height="34" rx="4"/>
<text class="mono" x="210" y="82" text-anchor="middle">df[&#x27;foo&#x27;]</text>
<text class="s m" x="210" y="112" text-anchor="middle">acts as a copy</text>
<path class="ln" d="M280,77 H316" marker-end="url(#d160b1)"/>
<rect class="bxw" x="320" y="60" width="120" height="34" rx="4"/>
<text class="mono" x="380" y="82" text-anchor="middle">[mask] = 100</text>
<text class="s wa" x="380" y="112" text-anchor="middle">only the temp</text>
<text class="s wa" x="20" y="140">df unchanged + ChainedAssignmentError warning</text>
<line class="gr" x1="20" y1="156" x2="440" y2="156"/>
<text class="s mono" x="20" y="180">df.loc[df[&#x27;bar&#x27;] &gt; 5, &#x27;foo&#x27;] = 100</text>
<rect class="bxo" x="20" y="194" width="80" height="34" rx="4"/>
<text class="mono" x="60" y="216" text-anchor="middle">df</text>
<path class="la" d="M100,211 H136" marker-end="url(#d160b2)"/>
<rect class="bxo" x="140" y="194" width="300" height="34" rx="4"/>
<text x="290" y="216" text-anchor="middle">.loc: one step on df itself</text>
<text class="s ok" x="20" y="256">df changes: set values on df directly</text>
<text class="s m" x="20" y="276">no SettingWithCopyWarning, no defensive .copy()</text>
</svg>
<figcaption>Two setitem steps change only a temporary copy; one .loc step changes df.</figcaption>
</figure>

- Install: "python -m pip install --upgrade pandas==3.0.*" or "conda install -c conda-forge pandas=3.0" (https://pandas.pydata.org/community/blog/pandas-3.0.html#obtaining-pandas-30).

### Source 3: InfoQ — independent third-party corroboration + community reaction
**URL:** https://www.infoq.com/news/2026/02/pandas-library/

A fresh non-pandas source (Robert Krzaczyński, 2026-02-11) that corroborates the official changes and adds the industry reaction.

- "The pandas team has released pandas 3.0.0, a major update that changes core behaviours around string handling, memory semantics, and datetime resolution, while removing a substantial amount of deprecated functionality" (https://www.infoq.com/news/2026/02/pandas-library/).
- String dtype (corroboration): "In pandas 3.0, string data is now stored using a dedicated `str` dtype instead of the previous `object` dtype from NumPy. ... The new string dtype only accepts string values and allows for missing values, simplifying the management of missing data. Code that checks for the `object` dtype or handles missing values in the old way may need to be updated" (https://www.infoq.com/news/2026/02/pandas-library/).
- CoW (corroboration): "Another change is the formal adoption of Copy-on-Write semantics. Indexing and subsetting operations now behave as if they return copies from the user's perspective, eliminating longstanding ambiguity between views and copies. As a result, chained assignment no longer works, `SettingWithCopyWarning` has been removed, and defensive `.copy()` calls are no longer necessary to silence warnings. Internally, pandas may still use views for performance, but the API guarantees predictable copy-like behavior" (https://www.infoq.com/news/2026/02/pandas-library/).
- Version/PyCapsule/zoneinfo (corroboration): "Under the hood, pandas 3.0 adds support for the Arrow PyCapsule interface, enabling zero-copy data exchange with Arrow-compatible systems. The release also raises the minimum requirement to Python 3.11 and NumPy 1.26.0, and shifts to the standard library's `zoneinfo` as the default timezone backend" (https://www.infoq.com/news/2026/02/pandas-library/).
- Community/Polars debate (context the official docs omit): a commenter wrote "Pandas has made a lot of poor design choices lately to be a more flexible 'pythonic' library at the expense of the core data science user base. I would recommend polars instead" and another "the industry has already embraced polars ... I don't think that whoever started to use polars would ever look back"; a pandas core developer replied "I'm not sure that the industry really moved away. I think pandas is still huge compared to Polars. But I fully agree that pandas API and performance are very far from Polars, even with those changes" (https://www.infoq.com/news/2026/02/pandas-library/).

### Source 4: Framework Training — fresh third-party overview with the only benchmark
**URL:** https://www.frameworktraining.co.uk/news-insights/pandas-3-new-dawn

A fresh training-company overview (2026-02-03) that adds market context, the upgrade pre-flags, and the only before/after timing figure in this item.

- Adoption context: "In the eighth annual Python Developers Survey (2024), JetBrains found that 80% of developers working in Data Science use pandas, whereas only 16% use Spark and 15% use Polars. ... On January 21st 2026 pandas 3.0 was released" (https://www.frameworktraining.co.uk/news-insights/pandas-3-new-dawn).
- String dtype, quoting the release notes: "a dedicated string data type is enabled by default (backed by PyArrow under the hood, if installed, otherwise falling back to being backed by NumPy object-dtype)". Effects: "String columns can only hold strings (or missing values)"; "It is now impossible to store a non-string value into a column intended / expected to hold strings"; missing values "represented using Nan (actually np.nan)" (https://www.frameworktraining.co.uk/news-insights/pandas-3-new-dawn).
- CoW (corroboration): "any subset or returned series /DataFrame always behaves as a copy of the original. Thus the original is never modified!" (https://www.frameworktraining.co.uk/news-insights/pandas-3-new-dawn).
- **Performance (the item's only timing):** "a short application that loaded a reasonable amount of data, did some simple DataFrame operations and stored the resulting data to an excel file. When run using pandas 2.2 this short application took about 55 seconds to run. When it was upgraded to Pandas 3.0 it took about 34 seconds to run with no other changes. Whilst this was not an extensive performance test by any means it does illustrate the general trend being reported by those using Pandas 3.0" (https://www.frameworktraining.co.uk/news-insights/pandas-3-new-dawn).

<figure class="dg">
<svg viewBox="0 0 460 236" role="img" aria-label="Bars: in the 2024 JetBrains survey 80 percent of data science developers use pandas, 16 percent Spark, 15 percent Polars. One app ran in 55 seconds on pandas 2.2 and 34 seconds on pandas 3.0."><title>Bars: in the 2024 JetBrains survey 80 percent of data science developers use pandas, 16 percent Spark, 15 percent Polars. One app ran in 55 seconds on pandas 2.2 and 34 seconds on pandas 3.0.</title><desc>pandas is still far more used than Spark or Polars, and one small test ran 55 s to 34 s after the upgrade.</desc>
<text class="h" x="20" y="22">Numbers in the Framework Training note</text>
<text class="s m" x="20" y="46">Data Science devs using it (JetBrains 2024)</text>
<text class="s" x="20" y="67">pandas</text>
<rect class="bxa" x="100" y="56" width="240" height="14" rx="2"/>
<text class="s" x="346" y="67">80%</text>
<text class="s" x="20" y="91">Spark</text>
<rect class="bx" x="100" y="80" width="48" height="14" rx="2"/>
<text class="s" x="154" y="91">16%</text>
<text class="s" x="20" y="115">Polars</text>
<rect class="bx" x="100" y="104" width="45" height="14" rx="2"/>
<text class="s" x="151" y="115">15%</text>
<text class="s m" x="20" y="152">one app&#x27;s run time (not a real benchmark)</text>
<text class="s" x="20" y="173">pandas 2.2</text>
<rect class="bxw" x="100" y="162" width="220" height="14" rx="2"/>
<text class="s" x="326" y="173">55 s</text>
<text class="s" x="20" y="197">pandas 3.0</text>
<rect class="bxo" x="100" y="186" width="136" height="14" rx="2"/>
<text class="s" x="242" y="197">34 s</text>
<text class="s ok" x="100" y="224">about 38% less time, same code</text>
</svg>
<figcaption>pandas is still far more used than Spark or Polars, and one small test ran 55 s to 34 s after the upgrade.</figcaption>
</figure>

- Upgrade pre-flags (try CoW + string dtype on 2.3 without upgrading): `pd.options.future.infer_string = True` and `pd.options.mode.copy_on_write = True`; "Pandas 3.0 requires Python 3.11 or newer" (https://www.frameworktraining.co.uk/news-insights/pandas-3-new-dawn).

## Synthesis

Read together, the four sources agree on the same release picture, at different levels of independence:

1. **It is a major, partly-breaking release that made two opt-in-era features mandatory.** CoW went from an opt-in (`pd.options.mode.copy_on_write = True`, pandas 1.5) to "the default and only mode" in pandas 3.0 — "Setting the option `mode.copy_on_write` no longer has any impact. The option is deprecated and will be removed in pandas 4.0" (https://pandas.pydata.org/docs/whatsnew/v3.0.0.html). The string dtype went from an optional PyArrow dtype (item 160) to inferred-by-default `str` (https://pandas.pydata.org/docs/whatsnew/v3.0.0.html#dedicated-string-data-type-by-default).
2. **The string dtype is Arrow-backed when `pyarrow` is present, and changes what "a string column is":** inferred by default, strings-only (non-string setitem fails), `np.nan` sentinel, and `.dtype`/sentinel checks break (https://pandas.pydata.org/docs/whatsnew/v3.0.0.html#dedicated-string-data-type-by-default; https://pandas.pydata.org/community/blog/pandas-3.0.html#1-dedicated-string-data-type-by-default).
3. **CoW's user-facing rule is "any derived object always behaves as a copy"**, so chained assignment is dead and `SettingWithCopyWarning` is removed, while views remain only an internal optimization (https://pandas.pydata.org/docs/whatsnew/v3.0.0.html#consistent-copy-view-behaviour-with-copy-on-write; https://www.infoq.com/news/2026/02/pandas-library/; https://www.frameworktraining.co.uk/news-insights/pandas-3-new-dawn).
4. **Supporting changes round out the release:** datetime/timedelta resolution inference (microseconds default instead of nanoseconds), `zoneinfo` over `pytz` by default, `pd.col()` expressions, the Arrow PyCapsule interface, and the 3-stage deprecation policy (https://pandas.pydata.org/docs/whatsnew/v3.0.0.html).
5. **The upgrade story is "2.3 first, then 3.0, install `pyarrow`":** Python 3.11+ is required (https://pandas.pydata.org/docs/whatsnew/v3.0.0.html); users can preview the two behaviours on 2.3 via `pd.options.future.infer_string` and `pd.options.mode.copy_on_write` (https://www.frameworktraining.co.uk/news-insights/pandas-3-new-dawn).
6. **The third-party corroboration is independent and adds context:** InfoQ confirms the changes and surfaces the Polars-competition reaction (https://www.infoq.com/news/2026/02/pandas-library/); Framework Training adds the adoption stat and the only timing (55s→34s), self-described "not an extensive performance test" (https://www.frameworktraining.co.uk/news-insights/pandas-3-new-dawn).

## Relationship to the rest of the tree

- **Child 162** ("Copy-on-write semantics") goes deeper into the CoW *mechanics* (weakrefs, lazy copies, read-only arrays, migration patterns). This parent keeps CoW at the "default-and-only-mode + API contract" level and adds the string dtype and the wider release, so the two are complementary rather than redundant.
- **Parent 158** ("Copy-on-Write and the Future") and siblings 159/160 (pandas 2.0 PyArrow dtypes, Arrow-backed columns) set up this node: 3.0 is where CoW and the string dtype stop being optional.
- **Siblings 163–165** ("When Pandas Isn't Enough", Polars, DuckDB) are the reaction side of the same lineage — the "pandas vs Polars" debate this release triggered is visible in the InfoQ note above.
