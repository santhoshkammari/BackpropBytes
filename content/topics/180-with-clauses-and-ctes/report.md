# 180 — WITH clauses and CTEs

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

SQL gives you two tools for auxiliary queries: a subquery inside a larger statement, and a `WITH` clause that names it. The noun is CTE — Common Table Expression. Microsoft Learn treats `WITH` as the clause and CTE as the statement. Wikipedia treats it as "a temporary named result set." The semantics that matter are three: (1) `WITH` attaches to one primary statement and the auxiliary statements are used by it; (2) the CTE is not a table stored in a temporary place, it is a query expression evaluated once; (3) `WITH ... RECURSIVE` adds a self-referential term, unpacked as non-recursive term, UNION, then recursive term until the working table is empty. The PostgreSQL manual defines the first clearly: "`WITH` provides a way to write auxiliary statements for use in a larger query... can be thought of as defining temporary tables that exist just for one query." That phrase is the wording the forest-fire keeps to the user: the plan of SQL writes the statement as one statement. The plan reads like a readable query: the secondary statement named once, and then used by the primary.

<figure class="dg">
<svg viewBox="0 0 420 526" role="img" aria-label="Toy orders table with 5 rows. The CTE regional_sales sums amount per region: East 80, North 5, West 120, total 205. The CTE top_regions keeps regions above 205 divided by 10, so East and West; North is out. The primary SELECT groups the orders of those regions by region and product: East A 2 units 50, East B 1 unit 30, West A 6 units 120."><title>Toy orders table with 5 rows. The CTE regional_sales sums amount per region: East 80, North 5, West 120, total 205. The CTE top_regions keeps regions above 205 divided by 10, so East and West; North is out. The primary SELECT groups the orders of those regions by region and product: East A 2 units 50, East B 1 unit 30, West A 6 units 120.</title><desc>The PostgreSQL example run on toy rows: each CTE is a named step the next one reads, and only the last SELECT returns rows (checked in sqlite3).</desc>
<defs><marker id="d179a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text x="210" y="18" text-anchor="middle" class="s m">orders (toy rows)</text>
<rect class="bxa" x="65" y="24" width="290" height="18" rx="3"/>
<text x="100" y="36" text-anchor="middle" class="s">region</text>
<text x="170" y="36" text-anchor="middle" class="s">product</text>
<text x="245" y="36" text-anchor="middle" class="s">quantity</text>
<text x="320" y="36" text-anchor="middle" class="s">amount</text>
<rect class="bx" x="65" y="42" width="290" height="18" rx="0"/>
<text x="100" y="54" text-anchor="middle" class="s">East</text>
<text x="170" y="54" text-anchor="middle" class="s">A</text>
<text x="245" y="54" text-anchor="middle" class="s">2</text>
<text x="320" y="54" text-anchor="middle" class="s">50</text>
<rect class="bx" x="65" y="60" width="290" height="18" rx="0"/>
<text x="100" y="72" text-anchor="middle" class="s">East</text>
<text x="170" y="72" text-anchor="middle" class="s">B</text>
<text x="245" y="72" text-anchor="middle" class="s">1</text>
<text x="320" y="72" text-anchor="middle" class="s">30</text>
<rect class="bx" x="65" y="78" width="290" height="18" rx="0"/>
<text x="100" y="90" text-anchor="middle" class="s">West</text>
<text x="170" y="90" text-anchor="middle" class="s">A</text>
<text x="245" y="90" text-anchor="middle" class="s">5</text>
<text x="320" y="90" text-anchor="middle" class="s">100</text>
<rect class="bx" x="65" y="96" width="290" height="18" rx="0"/>
<text x="100" y="108" text-anchor="middle" class="s">West</text>
<text x="170" y="108" text-anchor="middle" class="s">A</text>
<text x="245" y="108" text-anchor="middle" class="s">1</text>
<text x="320" y="108" text-anchor="middle" class="s">20</text>
<rect class="bx" x="65" y="114" width="290" height="18" rx="0"/>
<text x="100" y="126" text-anchor="middle" class="s">North</text>
<text x="170" y="126" text-anchor="middle" class="s">B</text>
<text x="245" y="126" text-anchor="middle" class="s">1</text>
<text x="320" y="126" text-anchor="middle" class="s">5</text>
<path class="gr" d="M135,24V132"/>
<path class="gr" d="M205,24V132"/>
<path class="gr" d="M285,24V132"/>
<path class="la" d="M210,134V148" marker-end="url(#d179a1)"/>
<rect class="bxa" x="20" y="150" width="380" height="40" rx="4"/>
<text x="30" y="166" class="s mono">WITH regional_sales AS</text>
<text x="30" y="183" class="s mono">  (SELECT region, SUM(amount) ... GROUP BY region)</text>
<rect class="bxa" x="125" y="198" width="170" height="18" rx="3"/>
<text x="160" y="210" text-anchor="middle" class="s">region</text>
<text x="245" y="210" text-anchor="middle" class="s">total_sales</text>
<rect class="bx" x="125" y="216" width="170" height="18" rx="0"/>
<text x="160" y="228" text-anchor="middle" class="s">East</text>
<text x="245" y="228" text-anchor="middle" class="s">80</text>
<rect class="bxw" x="125" y="234" width="170" height="18" rx="0"/>
<text x="160" y="246" text-anchor="middle" class="s">North</text>
<text x="245" y="246" text-anchor="middle" class="s">5</text>
<rect class="bx" x="125" y="252" width="170" height="18" rx="0"/>
<text x="160" y="264" text-anchor="middle" class="s">West</text>
<text x="245" y="264" text-anchor="middle" class="s">120</text>
<path class="gr" d="M195,198V270"/>
<text x="302" y="244" class="s m">sum 205</text>
<path class="la" d="M210,272V286" marker-end="url(#d179a1)"/>
<rect class="bxa" x="20" y="288" width="380" height="24" rx="4"/>
<text x="30" y="304" class="s mono">top_regions AS (... WHERE total_sales &gt; 205/10)</text>
<rect class="bxa" x="160" y="320" width="100" height="18" rx="3"/>
<text x="210" y="332" text-anchor="middle" class="s">region</text>
<rect class="bx" x="160" y="338" width="100" height="18" rx="0"/>
<text x="210" y="350" text-anchor="middle" class="s">East</text>
<rect class="bx" x="160" y="356" width="100" height="18" rx="0"/>
<text x="210" y="368" text-anchor="middle" class="s">West</text>
<text x="268" y="352" class="s wa">North 5 &lt; 20.5: out</text>
<path class="la" d="M210,376V390" marker-end="url(#d179a1)"/>
<rect class="bxa" x="20" y="392" width="380" height="40" rx="4"/>
<text x="30" y="408" class="s mono">SELECT region, product, SUM(quantity), SUM(amount)</text>
<text x="30" y="425" class="s mono">FROM orders WHERE region IN top_regions ...</text>
<rect class="bxo" x="50" y="444" width="350" height="18" rx="3"/>
<text x="80" y="456" text-anchor="middle" class="s">region</text>
<text x="145" y="456" text-anchor="middle" class="s">product</text>
<text x="235" y="456" text-anchor="middle" class="s">product_units</text>
<text x="345" y="456" text-anchor="middle" class="s">product_sales</text>
<rect class="bx" x="50" y="462" width="350" height="18" rx="0"/>
<text x="80" y="474" text-anchor="middle" class="s">East</text>
<text x="145" y="474" text-anchor="middle" class="s">A</text>
<text x="235" y="474" text-anchor="middle" class="s">2</text>
<text x="345" y="474" text-anchor="middle" class="s">50</text>
<rect class="bx" x="50" y="480" width="350" height="18" rx="0"/>
<text x="80" y="492" text-anchor="middle" class="s">East</text>
<text x="145" y="492" text-anchor="middle" class="s">B</text>
<text x="235" y="492" text-anchor="middle" class="s">1</text>
<text x="345" y="492" text-anchor="middle" class="s">30</text>
<rect class="bx" x="50" y="498" width="350" height="18" rx="0"/>
<text x="80" y="510" text-anchor="middle" class="s">West</text>
<text x="145" y="510" text-anchor="middle" class="s">A</text>
<text x="235" y="510" text-anchor="middle" class="s">6</text>
<text x="345" y="510" text-anchor="middle" class="s">120</text>
<path class="gr" d="M110,444V516"/>
<path class="gr" d="M180,444V516"/>
<path class="gr" d="M290,444V516"/>
</svg>
<figcaption>The PostgreSQL example run on toy rows: each CTE is a named step the next one reads, and only the last SELECT returns rows (checked in sqlite3).</figcaption>
</figure>

## Deep reads

### Source 1: PostgreSQL docs — 7.8. WITH Queries (Common Table Expressions)
**URL:** https://www.postgresql.org/docs/current/queries-with.html
- "`WITH` provides a way to write auxiliary statements for use in a larger query. These statements, which are often referred to as Common Table Expressions or CTEs, can be thought of as defining temporary tables that exist just for one query."
- "Each auxiliary statement in a `WITH` clause can be a `SELECT`, `INSERT`, `UPDATE`, `DELETE`, or `MERGE`; and the `WITH` clause itself is attached to a primary statement that can also be a `SELECT`, `INSERT`, `UPDATE`, `DELETE`, or `MERGE`."
- "The basic value of `SELECT` in `WITH` is to break down complicated queries into simpler parts." Two CTEs chained, `regional_sales` then `top_regions`; "This example could have been written without `WITH`, but we'd have needed two levels of nested sub-`SELECT`s."
- Recursive: "The optional `RECURSIVE` modifier changes `WITH` from a mere syntactic convenience into a feature that accomplishes things not otherwise possible in standard SQL." Pattern: non-recursive term, UNION (or UNION ALL), then recursive term.

<figure class="dg">
<svg viewBox="0 0 420 350" role="img" aria-label="The recursive CTE from the PostgreSQL docs. The non-recursive term puts 1 in the working table. Each pass runs the recursive term on the working table: pass 1 gives 2, pass 99 gives 100, pass 100 gives nothing because 100 is not below 100, so it stops with 100 rows. The sum is 5050."><title>The recursive CTE from the PostgreSQL docs. The non-recursive term puts 1 in the working table. Each pass runs the recursive term on the working table: pass 1 gives 2, pass 99 gives 100, pass 100 gives nothing because 100 is not below 100, so it stops with 100 rows. The sum is 5050.</title><desc>WITH RECURSIVE runs the non-recursive term once, then the recursive term on the last new rows until a pass adds none (100 rows, sum 5050, checked in sqlite3).</desc>
<rect class="bx" x="20" y="10" width="380" height="116" rx="4"/>
<text x="32" y="28" class="s mono">WITH RECURSIVE t(n) AS (</text>
<text x="46.4" y="45" class="s mono">VALUES (1)</text>
<text x="46.4" y="62" class="s mono">UNION ALL</text>
<text x="46.4" y="79" class="s mono">SELECT n+1 FROM t WHERE n &lt; 100</text>
<text x="32" y="96" class="s mono">)</text>
<text x="32" y="113" class="s mono">SELECT sum(n) FROM t;</text>
<text x="392" y="45" text-anchor="end" class="s ac">non-recursive term</text>
<text x="392" y="79" text-anchor="end" class="s ok">recursive term</text>
<rect class="bxa" x="55" y="144" width="310" height="20" rx="3"/>
<text x="110" y="158" text-anchor="middle" class="s">step</text>
<text x="220" y="158" text-anchor="middle" class="s">working table</text>
<text x="320" y="158" text-anchor="middle" class="s">result rows</text>
<rect class="bxa" x="55" y="164" width="310" height="20" rx="0"/>
<text x="110" y="178" text-anchor="middle" class="s">start</text>
<text x="220" y="178" text-anchor="middle" class="s">{1}</text>
<text x="320" y="178" text-anchor="middle" class="s">1</text>
<rect class="bx" x="55" y="184" width="310" height="20" rx="0"/>
<text x="110" y="198" text-anchor="middle" class="s">pass 1</text>
<text x="220" y="198" text-anchor="middle" class="s">{2}</text>
<text x="320" y="198" text-anchor="middle" class="s">2</text>
<rect class="bx" x="55" y="204" width="310" height="20" rx="0"/>
<text x="110" y="218" text-anchor="middle" class="s">pass 2</text>
<text x="220" y="218" text-anchor="middle" class="s">{3}</text>
<text x="320" y="218" text-anchor="middle" class="s">3</text>
<rect class="bx" x="55" y="224" width="310" height="20" rx="0"/>
<text x="110" y="238" text-anchor="middle" class="s">⋮</text>
<text x="220" y="238" text-anchor="middle" class="s">⋮</text>
<text x="320" y="238" text-anchor="middle" class="s">⋮</text>
<rect class="bx" x="55" y="244" width="310" height="20" rx="0"/>
<text x="110" y="258" text-anchor="middle" class="s">pass 99</text>
<text x="220" y="258" text-anchor="middle" class="s">{100}</text>
<text x="320" y="258" text-anchor="middle" class="s">100</text>
<rect class="bxw" x="55" y="264" width="310" height="20" rx="0"/>
<text x="110" y="278" text-anchor="middle" class="s">pass 100</text>
<text x="220" y="278" text-anchor="middle" class="s">empty</text>
<text x="320" y="278" text-anchor="middle" class="s">stop</text>
<path class="gr" d="M165,144V284"/>
<path class="gr" d="M275,144V284"/>
<text x="210" y="302" text-anchor="middle" class="s wa">pass 100: 100 &lt; 100 is false, nothing new</text>
<rect class="bxo" x="80" y="314" width="260" height="26" rx="4"/>
<text x="210" y="332" text-anchor="middle" class="s mono">SELECT sum(n) → 5050</text>
</svg>
<figcaption>WITH RECURSIVE runs the non-recursive term once, then the recursive term on the last new rows until a pass adds none (100 rows, sum 5050, checked in sqlite3).</figcaption>
</figure>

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
