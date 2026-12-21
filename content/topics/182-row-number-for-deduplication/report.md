# 182 — ROW_NUMBER for deduplication

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

A duplicate row is a row whose identifying columns repeat. To remove it you need two facts: which rows are duplicates of each other, and which one to keep. The standard answer is a two-step pipeline. First, partition the rows by their identifying columns and number them. Second, delete everything except the one you want to keep. `ROW_NUMBER()` does the first step: it returns "the number of the current row within its partition, counting from 1." A duplicate group is one partition; the first row is the survivor, everything after it goes. The CTE wraps the numbered query in a name, and a `DELETE` (or a `SELECT ... WHERE row_num = 1`) completes the operation. DataCamp lays the pipeline out explicitly; SQLServerCentral's "Deleting duplicate records with a CTE" thread carries the same pattern with `DELETE FROM DupRecords WHERE RowNumber > 1`. The three clauses you actually type are: the PARTITION BY (which defines the duplicate group), the ORDER BY (which defines which row wins the `1`), and the delete filter (`row_num > 1`).

<figure class="dg">
<svg viewBox="0 0 420 260" role="img" aria-label="Customers with IDs 1 to 6 and names Ana, Ben, Ana, Cai, Ben, Ana. ROW_NUMBER over PARTITION BY Name ORDER BY ID numbers Ana rows 1, 3, 6 as 1, 2, 3, Ben rows 2, 5 as 1, 2, and Cai row 4 as 1. Rows numbered 1 survive: IDs 1, 2, 4. Rows 3, 6 and 5 are the duplicates to delete."><title>Customers with IDs 1 to 6 and names Ana, Ben, Ana, Cai, Ben, Ana. ROW_NUMBER over PARTITION BY Name ORDER BY ID numbers Ana rows 1, 3, 6 as 1, 2, 3, Ben rows 2, 5 as 1, 2, and Cai row 4 as 1. Rows numbered 1 survive: IDs 1, 2, 4. Rows 3, 6 and 5 are the duplicates to delete.</title><desc>Each Name is one partition; the row numbered 1 survives and every row with RowNum &gt; 1 is a duplicate (checked in sqlite3).</desc>
<defs><marker id="d181a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d181a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text x="210" y="16" text-anchor="middle" class="s mono ac">ROW_NUMBER() OVER (PARTITION BY Name ORDER BY ID)</text>
<text x="60" y="42" text-anchor="middle" class="s m">customers</text>
<rect class="bxa" x="10" y="48" width="100" height="20" rx="3"/>
<text x="30" y="62" text-anchor="middle" class="s">ID</text>
<text x="80" y="62" text-anchor="middle" class="s">Name</text>
<rect class="bx" x="10" y="68" width="100" height="20" rx="0"/>
<text x="30" y="82" text-anchor="middle" class="s">1</text>
<text x="80" y="82" text-anchor="middle" class="s">Ana</text>
<rect class="bx" x="10" y="88" width="100" height="20" rx="0"/>
<text x="30" y="102" text-anchor="middle" class="s">2</text>
<text x="80" y="102" text-anchor="middle" class="s">Ben</text>
<rect class="bx" x="10" y="108" width="100" height="20" rx="0"/>
<text x="30" y="122" text-anchor="middle" class="s">3</text>
<text x="80" y="122" text-anchor="middle" class="s">Ana</text>
<rect class="bx" x="10" y="128" width="100" height="20" rx="0"/>
<text x="30" y="142" text-anchor="middle" class="s">4</text>
<text x="80" y="142" text-anchor="middle" class="s">Cai</text>
<rect class="bx" x="10" y="148" width="100" height="20" rx="0"/>
<text x="30" y="162" text-anchor="middle" class="s">5</text>
<text x="80" y="162" text-anchor="middle" class="s">Ben</text>
<rect class="bx" x="10" y="168" width="100" height="20" rx="0"/>
<text x="30" y="182" text-anchor="middle" class="s">6</text>
<text x="80" y="182" text-anchor="middle" class="s">Ana</text>
<path class="gr" d="M50,48V188"/>
<text x="220" y="42" text-anchor="middle" class="s m">numbered per Name</text>
<rect class="bxa" x="140" y="48" width="160" height="20" rx="3"/>
<text x="168" y="62" text-anchor="middle" class="s">Name</text>
<text x="216" y="62" text-anchor="middle" class="s">ID</text>
<text x="268" y="62" text-anchor="middle" class="s">RowNum</text>
<rect class="bxo" x="140" y="68" width="160" height="20" rx="0"/>
<text x="168" y="82" text-anchor="middle" class="s">Ana</text>
<text x="216" y="82" text-anchor="middle" class="s">1</text>
<text x="268" y="82" text-anchor="middle" class="s">1</text>
<rect class="bxw" x="140" y="88" width="160" height="20" rx="0"/>
<text x="168" y="102" text-anchor="middle" class="s">Ana</text>
<text x="216" y="102" text-anchor="middle" class="s">3</text>
<text x="268" y="102" text-anchor="middle" class="s">2</text>
<rect class="bxw" x="140" y="108" width="160" height="20" rx="0"/>
<text x="168" y="122" text-anchor="middle" class="s">Ana</text>
<text x="216" y="122" text-anchor="middle" class="s">6</text>
<text x="268" y="122" text-anchor="middle" class="s">3</text>
<rect class="bxo" x="140" y="128" width="160" height="20" rx="0"/>
<text x="168" y="142" text-anchor="middle" class="s">Ben</text>
<text x="216" y="142" text-anchor="middle" class="s">2</text>
<text x="268" y="142" text-anchor="middle" class="s">1</text>
<rect class="bxw" x="140" y="148" width="160" height="20" rx="0"/>
<text x="168" y="162" text-anchor="middle" class="s">Ben</text>
<text x="216" y="162" text-anchor="middle" class="s">5</text>
<text x="268" y="162" text-anchor="middle" class="s">2</text>
<rect class="bxo" x="140" y="168" width="160" height="20" rx="0"/>
<text x="168" y="182" text-anchor="middle" class="s">Cai</text>
<text x="216" y="182" text-anchor="middle" class="s">4</text>
<text x="268" y="182" text-anchor="middle" class="s">1</text>
<path class="gr" d="M196,48V188"/>
<path class="gr" d="M236,48V188"/>
<path class="la" d="M136,128H304"/>
<path class="la" d="M136,168H304"/>
<path class="la" d="M112,108H136" marker-end="url(#d181a1)"/>
<text x="372" y="42" text-anchor="middle" class="s m">RowNum = 1</text>
<rect class="bxo" x="330" y="48" width="84" height="20" rx="3"/>
<text x="346" y="62" text-anchor="middle" class="s">ID</text>
<text x="388" y="62" text-anchor="middle" class="s">Name</text>
<rect class="bx" x="330" y="68" width="84" height="20" rx="0"/>
<text x="346" y="82" text-anchor="middle" class="s">1</text>
<text x="388" y="82" text-anchor="middle" class="s">Ana</text>
<rect class="bx" x="330" y="88" width="84" height="20" rx="0"/>
<text x="346" y="102" text-anchor="middle" class="s">2</text>
<text x="388" y="102" text-anchor="middle" class="s">Ben</text>
<rect class="bx" x="330" y="108" width="84" height="20" rx="0"/>
<text x="346" y="122" text-anchor="middle" class="s">4</text>
<text x="388" y="122" text-anchor="middle" class="s">Cai</text>
<path class="gr" d="M362,48V128"/>
<path class="lo" d="M302,98H326" marker-end="url(#d181a2)"/>
<text x="10" y="212" class="s ac">partition lines: Ana | Ben | Cai</text>
<text x="10" y="230" class="s wa">highlighted RowNum &gt; 1 (IDs 3, 6, 5): DELETE</text>
<text x="10" y="248" class="s ok">survivors: one row per Name, 6 rows → 3</text>
</svg>
<figcaption>Each Name is one partition; the row numbered 1 survives and every row with RowNum &gt; 1 is a duplicate (checked in sqlite3).</figcaption>
</figure>

## Deep reads

### Source 1: DataCamp — SQL Remove Duplicates
**URL:** https://www.datacamp.com/tutorial/sql-remove-duplicates
- "Use `ROW_NUMBER()` with a CTE and `DELETE` for precise control over which duplicates to remove permanently."
- Identify first: "Rows where `row_num > 1` are duplicates."
- Dedup: `WITH CTE AS (SELECT ID, Name, ROW_NUMBER() OVER (PARTITION BY Name ORDER BY ID ASC) AS RowNum FROM customers) SELECT ID, Name FROM CTE WHERE RowNum = 1;`
- "This method works well for modern versions of SQL Server, MySQL, and PostgreSQL."
- Large datasets: "use temporary tables to batch-process duplicate removal safely."

<figure class="dg">
<svg viewBox="0 0 420 200" role="img" aria-label="IDs per name: Ana 1, 3, 6; Ben 2, 5; Cai 4. With ORDER BY ID ascending the survivors are 1 Ana, 2 Ben, 4 Cai. With ORDER BY ID descending they are 6 Ana, 5 Ben, 4 Cai."><title>IDs per name: Ana 1, 3, 6; Ben 2, 5; Cai 4. With ORDER BY ID ascending the survivors are 1 Ana, 2 Ben, 4 Cai. With ORDER BY ID descending they are 6 Ana, 5 Ben, 4 Cai.</title><desc>The ORDER BY inside OVER decides which copy gets RowNum 1: ascending keeps the lowest ID, descending the highest.</desc>
<defs><marker id="d181b1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d181b2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="40" y="10" width="340" height="26" rx="4"/>
<text x="210" y="28" text-anchor="middle" class="s mono">Ana: 1, 3, 6 | Ben: 2, 5 | Cai: 4</text>
<path class="la" d="M150,36L110,62" marker-end="url(#d181b1)"/>
<path class="lo" d="M270,36L310,62" marker-end="url(#d181b2)"/>
<text x="110" y="80" text-anchor="middle" class="s mono ac">ORDER BY ID ASC</text>
<text x="310" y="80" text-anchor="middle" class="s mono ok">ORDER BY ID DESC</text>
<rect class="bxa" x="60" y="90" width="100" height="20" rx="3"/>
<text x="80" y="104" text-anchor="middle" class="s">ID</text>
<text x="130" y="104" text-anchor="middle" class="s">Name</text>
<rect class="bx" x="60" y="110" width="100" height="20" rx="0"/>
<text x="80" y="124" text-anchor="middle" class="s">1</text>
<text x="130" y="124" text-anchor="middle" class="s">Ana</text>
<rect class="bx" x="60" y="130" width="100" height="20" rx="0"/>
<text x="80" y="144" text-anchor="middle" class="s">2</text>
<text x="130" y="144" text-anchor="middle" class="s">Ben</text>
<rect class="bx" x="60" y="150" width="100" height="20" rx="0"/>
<text x="80" y="164" text-anchor="middle" class="s">4</text>
<text x="130" y="164" text-anchor="middle" class="s">Cai</text>
<path class="gr" d="M100,90V170"/>
<rect class="bxo" x="260" y="90" width="100" height="20" rx="3"/>
<text x="280" y="104" text-anchor="middle" class="s">ID</text>
<text x="330" y="104" text-anchor="middle" class="s">Name</text>
<rect class="bx" x="260" y="110" width="100" height="20" rx="0"/>
<text x="280" y="124" text-anchor="middle" class="s">6</text>
<text x="330" y="124" text-anchor="middle" class="s">Ana</text>
<rect class="bx" x="260" y="130" width="100" height="20" rx="0"/>
<text x="280" y="144" text-anchor="middle" class="s">5</text>
<text x="330" y="144" text-anchor="middle" class="s">Ben</text>
<rect class="bx" x="260" y="150" width="100" height="20" rx="0"/>
<text x="280" y="164" text-anchor="middle" class="s">4</text>
<text x="330" y="164" text-anchor="middle" class="s">Cai</text>
<path class="gr" d="M300,90V170"/>
<text x="110" y="188" text-anchor="middle" class="s m">keeps the lowest ID</text>
<text x="310" y="188" text-anchor="middle" class="s m">keeps the highest ID</text>
</svg>
<figcaption>The ORDER BY inside OVER decides which copy gets RowNum 1: ascending keeps the lowest ID, descending the highest.</figcaption>
</figure>

### Source 2: SQLServerCentral forum — Deleting duplicate records with a CTE
**URL:** https://www.sqlservercentral.com/forums/topic/deleting-duplicate-records-with-a-cte
- The pattern: `WITH DupRecords AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY fName, EmpID, Department, City ORDER BY ID) AS RowNumber FROM dbo.DeleteDuplicateRecords) DELETE FROM DupRecords WHERE RowNumber > 1`
- Grant Fritchey: "A CTE is not a table. It's just a query."

### Source 3: PostgreSQL docs — 9.22. Window Functions
**URL:** https://www.postgresql.org/docs/current/functions-window.html
- `row_number () → bigint`: "Returns the number of the current row within its partition, counting from 1."
- "These functions must be invoked using window function syntax, i.e., an OVER clause is required."

## The single fact

**To remove duplicate rows, partition by the identifying columns, order within the partition, and number each row with `ROW_NUMBER()`; the partition's `ROW_NUMBER = 1` row is the survivor and `ROW_NUMBER > 1` rows are deleted.**

## What is still missing

- A full worked example against a real DB (this is a report, not a lab).
- Deduplication on a composite key that spans a self-join or a multi-table key.
- Performance at very large scale: `ROW_NUMBER()` on an unindexed table requires a sort, and the cost model is engine-specific.
- The next item: RANK and DENSE_RANK, LAG and LEAD, running aggregates.

## Next targets

- Item 183: "RANK and DENSE_RANK, LAG, LEAD, running aggregates"
