# 182 — ROW_NUMBER for deduplication

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

A duplicate row is a row whose identifying columns repeat. To remove it you need two facts: which rows are duplicates of each other, and which one to keep. The standard answer is a two-step pipeline. First, partition the rows by their identifying columns and number them. Second, delete everything except the one you want to keep. `ROW_NUMBER()` does the first step: it returns "the number of the current row within its partition, counting from 1." A duplicate group is one partition; the first row is the survivor, everything after it goes. The CTE wraps the numbered query in a name, and a `DELETE` (or a `SELECT ... WHERE row_num = 1`) completes the operation. DataCamp lays the pipeline out explicitly; SQLServerCentral's "Deleting duplicate records with a CTE" thread carries the same pattern with `DELETE FROM DupRecords WHERE RowNumber > 1`. The three clauses you actually type are: the PARTITION BY (which defines the duplicate group), the ORDER BY (which defines which row wins the `1`), and the delete filter (`row_num > 1`).

## Deep reads

### Source 1: DataCamp — SQL Remove Duplicates
**URL:** https://www.datacamp.com/tutorial/sql-remove-duplicates
- "Use `ROW_NUMBER()` with a CTE and `DELETE` for precise control over which duplicates to remove permanently."
- Identify first: "Rows where `row_num > 1` are duplicates."
- Dedup: `WITH CTE AS (SELECT ID, Name, ROW_NUMBER() OVER (PARTITION BY Name ORDER BY ID ASC) AS RowNum FROM customers) SELECT ID, Name FROM CTE WHERE RowNum = 1;`
- "This method works well for modern versions of SQL Server, MySQL, and PostgreSQL."
- Large datasets: "use temporary tables to batch-process duplicate removal safely."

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
