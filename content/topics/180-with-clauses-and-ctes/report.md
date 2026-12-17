# 180 — WITH clauses and CTEs

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

SQL gives you two tools for auxiliary queries: a subquery inside a larger statement, and a `WITH` clause that names it. The noun is CTE — Common Table Expression. Microsoft Learn treats `WITH` as the clause and CTE as the statement. Wikipedia treats it as "a temporary named result set." The semantics that matter are three: (1) `WITH` attaches to one primary statement and the auxiliary statements are used by it; (2) the CTE is not a table stored in a temporary place, it is a query expression evaluated once; (3) `WITH ... RECURSIVE` adds a self-referential term, unpacked as non-recursive term, UNION, then recursive term until the working table is empty. The PostgreSQL manual defines the first clearly: "`WITH` provides a way to write auxiliary statements for use in a larger query... can be thought of as defining temporary tables that exist just for one query." That phrase is the wording the forest-fire keeps to the user: the plan of SQL writes the statement as one statement. The plan reads like a readable query: the secondary statement named once, and then used by the primary.

## Deep reads

### Source 1: PostgreSQL docs — 7.8. WITH Queries (Common Table Expressions)
**URL:** https://www.postgresql.org/docs/current/queries-with.html
- "`WITH` provides a way to write auxiliary statements for use in a larger query. These statements, which are often referred to as Common Table Expressions or CTEs, can be thought of as defining temporary tables that exist just for one query."
- "Each auxiliary statement in a `WITH` clause can be a `SELECT`, `INSERT`, `UPDATE`, `DELETE`, or `MERGE`; and the `WITH` clause itself is attached to a primary statement that can also be a `SELECT`, `INSERT`, `UPDATE`, `DELETE`, or `MERGE`."
- "The basic value of `SELECT` in `WITH` is to break down complicated queries into simpler parts." Two CTEs chained, `regional_sales` then `top_regions`; "This example could have been written without `WITH`, but we'd have needed two levels of nested sub-`SELECT`s."
- Recursive: "The optional `RECURSIVE` modifier changes `WITH` from a mere syntactic convenience into a feature that accomplishes things not otherwise possible in standard SQL." Pattern: non-recursive term, UNION (or UNION ALL), then recursive term.

### Source 2: SQLServerCentral forum — Deleting duplicate records with a CTE
**URL:** https://www.sqlservercentral.com/forums/topic/deleting-duplicate-records-with-a-cte
- The pattern published: `WITH DupRecords AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY fName, EmpID, Department, City ORDER BY ID) AS RowNumber FROM dbo.DeleteDuplicateRecords) DELETE FROM DupRecords WHERE RowNumber > 1`
- Grant Fritchey: "A CTE is not a table. It's just a query. There is no data movement other than that described by the query."

### Source 3: DataCamp — SQL Remove Duplicates
**URL:** https://www.datacamp.com/tutorial/sql-remove-duplicates
- "Use `ROW_NUMBER()` with a CTE and `DELETE` for precise control over which duplicates to remove permanently."
- ROW_NUMBER + CTE: `WITH CTE AS (SELECT ID, Name, ROW_NUMBER() OVER (PARTITION BY Name ORDER BY ID ASC) AS RowNum FROM customers) SELECT ID, Name FROM CTE WHERE RowNum = 1;`
- Works on modern SQL Server, MySQL, and PostgreSQL.

## The single fact

**A `WITH` clause contains one or more auxiliary statements (CTEs) that a primary statement uses, the CTE is a named query, not a stored table, and `WITH ... RECURSIVE` adds the self-referential term that makes hierarchies and loops possible in SQL.**

## What is still missing

- Materialization decisions in the planner: PostgreSQL marks CTEs informational; other planners inlinable or not.
- SQL Server's recursive CTEs (WITH .. RECURSIVE) vs SQL Server's non-standard `RECURSIVE` handling in a longer recursive hierarchy.
- MERGE in WITH, and data-modifying CTEs with RETURNING.
- The recursion stop conditions and depth limits for hierarchical trees.
- The next item: window functions, when to use them over CTEs.

## Next targets

- Item 181: "Window functions" (window function definition, PARTITION BY, OVER, common set)
