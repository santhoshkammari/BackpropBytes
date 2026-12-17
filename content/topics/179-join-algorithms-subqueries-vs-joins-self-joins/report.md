# 179 — Join algorithms, subqueries vs joins, self-joins

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

The join clause is declarative — the user writes `INNER JOIN` and asks for data, but the database picks the algorithm. A query optimizer has two "basic freedoms": join order, which "does not change the final result set... however [has] an enormous impact on the cost", and join method, "given two tables and a join condition, multiple algorithms can produce the result set". The three fundamental ones are nested loop join, sort-merge join, and hash join, and each wins under different conditions, which makes the query plan the thing that actually measures the join's cost. Wikipedia also names the plan shapes (left-deep, right-deep, bushy) and the join index types used by Oracle and Teradata. dbSchema illustrates all three algorithms with EXPLAIN output sequences: a nested loop "takes the rows of one side one by one and, for each, finds its matches on the other side. It wins when one side has few rows, ideally found through an index" — the example is a single customer fetched through the primary key index into five orders. A hash join "reads the smaller side once into a hash table, keyed by the join column, and then reads the bigger side once, looking each row up" — the planner builds the hash from customers first. A merge join "reads both sides in the order of the join column and pairs them in one pass. It wins when both sides come sorted already, as indexes deliver them" — two index scans delivering rows sorted by order_id. The subquery side of the node is the second question: does the join run the same when the writer says `IN (SELECT ...)`? TechMixing says optimizers frequently rewrite the subquery into a join, "so the execution plan can look identical", and that correlated subqueries run once per outer row and cost CPU, logical reads, and time. The EXISTS path "stops at the first match" and is the case where the subquery is faster, while `IN` may convert into a semi-join. Self-join is the last layer: Wikipedia defines it as "joining a table to itself", using aliases for both copies, the canonical example being employees matched by country with a filter `F.EmployeeID < S.EmployeeID` to prevent duplicate pairings. From these the report states: joins are the stitching operation, the planner picks the physical algorithm, the subquery is usually just a rewrite, and the self-join joins a table to itself.

## Deep reads

### Source 1: Wikipedia — Join (SQL), Implementation section
**URL:** https://en.wikipedia.org/wiki/Join_(SQL)
- "A **query optimizer** determines how to execute a query containing joins. A query optimizer has two basic freedoms: 1. **Join order**: ... does not change the final result set. However, join-order could have an enormous impact on the cost... 2. **Join method**: Given two tables and a join condition, multiple algorithms can produce the result set."
- "Three fundamental algorithms for performing a binary join operation exist: nested loop join, sort-merge join and hash join."
- "One can classify query-plans involving joins as: left-deep, right-deep, bushy."
- "The choice becomes more complex as the number of tables involved in a query increases, with each table having different characteristics in record count, average record length (considering NULL fields) and available indexes."
- "Where Clause filters can also significantly impact query volume and cost."
- Wikipedia self-join: "A self-join is joining a table to itself."
- "Join indexes are database indexes that facilitate the processing of join queries in data warehouses."

### Source 2: dbSchema — How a join runs: nested loop, hash join, merge join
**URL:** https://dbschema.com/learn-sql/join-algorithms
- Nested loop: "takes the rows of one side one by one and, for each, finds its matches on the other side. It wins when one side has few rows, ideally found through an index." Example: "The primary key's index finds customer 7, one row, so orders is read only once for her matches."
- Hash join: "reads the smaller side once into a hash table, keyed by the join column, and then reads the bigger side once, looking each row up. It wins when both sides are whole tables without a useful order." Example: "The Hash step under it builds the table from customers, the smaller side; orders is scanned once against it."
- Merge join: "reads both sides in the order of the join column and pairs them in one pass. It wins when both sides come sorted already, as indexes deliver them, and when the answer has to be sorted anyway." Example: "Merge Join over two index scans: orders_pkey and order_items_pkey both deliver the rows sorted by order_id."
- Fallback: "A Nested Loop: each order looks its customer up in customers_pkey. The Memoize step remembers the customers it has already looked up."
- Plans as trees: "The plan of the hash join, in the SQL Editor of DbSchema."

### Source 3: TechMixing — SQL Joins vs Subqueries
**URL:** https://www.techmixing.com/2026/01/sql-joins-vs-subqueries-introduction-and-performance-differences-explained.html
- "Database optimizers often **rewrite subqueries into joins**. This means the execution plan can look identical whether you wrote a JOIN or IN (SELECT ...)."
- "In many cases, there is **no performance difference** because the optimizer converts them internally."
- Correlated subqueries: "If not optimized, the subquery may run **for each row** of the outer query... More CPU usage, more logical reads, increased execution time."
- "`EXISTS` stops at the first match which is great for filtering. Efficient with correlated logic."
- "`IN` ... may convert to a semi-join."
- "`JOIN` ... Ideal when retrieving columns from both tables."
- "SQL Server often converts this into a **semi-join**, making it as fast as a join."
- Benchmark table: Large datasets — Join; Small filtering — Subquery; Correlated logic — Join; EXISTS() — Subquery; Multiple columns — Join.
- "When in doubt, analyze the plan and measure performance under real workloads."

## The single fact

**A join is the stitching operation of SQL; the query plan decides its cost, with the three algorithms (nested loop for few rows via index, hash join for whole tables, merge join for sorted input), subqueries are often just rewritten into joins by the optimizer (EXISTS stops early, IN becomes a semi-join, correlated subqueries pay per-row), and a self-join collects records within a table by reading it twice against aliases — which means the "join" layer sits between what the write does and what the plan runs.**

## What is still missing

- Interactive EXPLAIN plans that show the plan tree — a worked exercise is lab work, not report text.
- The full index views and join indexes — only surface-mentioned above.
- The optimizer statistics and cost model that pick the algorithm — the node names the freedom, not the math.
- Specific engines' hints (`STRAIGHT_JOIN`, `SET enable_hashjoin = off`) are in the dbSchema article but the node should not be a reference.
- The next node, "WITH clauses and CTEs", covers the WITH clause and functional recursion.

## Next targets

- Item 180: "WITH clauses and CTEs" (the WITH clause, common table expressions, recursive CTEs)
- Item 181: "Window functions" (PARTITION BY, OVER, ranking window functions)
