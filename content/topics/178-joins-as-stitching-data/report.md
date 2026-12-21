# 178 — Joins as stitching data

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

The very first connection the SQL user makes is a join. Before any join there are separate tables - one thing per entity, linked only by their keys. The join clause is the operation that put them back together. Wikipedia defines it the cleanest way: "A **join** clause in the Structured Query Language (SQL) combines [columns] from one or more [tables] into a new table", and then in discussion terms: "Informally, a join stitches two tables and puts on the same row records with matching fields." That word "stitch" is the whole lesson. The pieces are the join source itself, the join type (inner, left, right, full, cross, self) which decided which table's rows survive, and the join condition which decides which rows match. freeCodeCamp describes the join as the operation that "allow[s] us to reconstruct our separated database tables back into the relationships that power our applications" - "A **join** is an operation that combines two rows together into one row." TutorialGateway puts the statement of result first: "The most important feature of SQL Server is Joins... Without Joins, there is no concept of data normalization because we have to store the entire data in one table." The story is this: a relational database stores facts split across tables. A query needs one row to have both facts. The join stiches them back into one row, using a join condition on a common key. The types decide whether unmatched rows show themselves as NULL, and the condition decides which rows stitch at all. Self joins stitch a table into itself. Multiple joins chain the stitching. The node below this one covers the join algorithms the planner picks to actually run those joins.

<figure class="dg">
<svg viewBox="0 0 420 370" role="img" aria-label="Employee has 6 rows and Department has 4 rows. Lines join rows with the same DepartmentID. Williams has NULL and Marketing, 35, has no employee, so neither has a line. The inner join result has 5 rows: Rafferty Sales, Jones Engineering, Heisenberg Engineering, Robinson Clerical, Smith Clerical."><title>Employee has 6 rows and Department has 4 rows. Lines join rows with the same DepartmentID. Williams has NULL and Marketing, 35, has no employee, so neither has a line. The inner join result has 5 rows: Rafferty Sales, Jones Engineering, Heisenberg Engineering, Robinson Clerical, Smith Clerical.</title><desc>Wikipedia's example tables: every pair of rows with equal DepartmentID becomes one result row; Williams and Marketing match nothing and drop out.</desc>
<defs><marker id="d177a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text x="105" y="24" text-anchor="middle" class="s m">Employee</text>
<rect class="bxa" x="10" y="30" width="190" height="20" rx="3"/>
<text x="55" y="44" text-anchor="middle" class="s">LastName</text>
<text x="150" y="44" text-anchor="middle" class="s">DepartmentID</text>
<rect class="bx" x="10" y="50" width="190" height="20" rx="0"/>
<text x="55" y="64" text-anchor="middle" class="s">Rafferty</text>
<text x="150" y="64" text-anchor="middle" class="s">31</text>
<rect class="bx" x="10" y="70" width="190" height="20" rx="0"/>
<text x="55" y="84" text-anchor="middle" class="s">Jones</text>
<text x="150" y="84" text-anchor="middle" class="s">33</text>
<rect class="bx" x="10" y="90" width="190" height="20" rx="0"/>
<text x="55" y="104" text-anchor="middle" class="s">Heisenberg</text>
<text x="150" y="104" text-anchor="middle" class="s">33</text>
<rect class="bx" x="10" y="110" width="190" height="20" rx="0"/>
<text x="55" y="124" text-anchor="middle" class="s">Robinson</text>
<text x="150" y="124" text-anchor="middle" class="s">34</text>
<rect class="bx" x="10" y="130" width="190" height="20" rx="0"/>
<text x="55" y="144" text-anchor="middle" class="s">Smith</text>
<text x="150" y="144" text-anchor="middle" class="s">34</text>
<rect class="bxw" x="10" y="150" width="190" height="20" rx="0"/>
<text x="55" y="164" text-anchor="middle" class="s">Williams</text>
<text x="150" y="164" text-anchor="middle" class="s">NULL</text>
<path class="gr" d="M100,30V170"/>
<text x="312" y="24" text-anchor="middle" class="s m">Department</text>
<rect class="bxa" x="214" y="30" width="196" height="20" rx="3"/>
<text x="264" y="44" text-anchor="middle" class="s">DepartmentID</text>
<text x="362" y="44" text-anchor="middle" class="s">Name</text>
<rect class="bx" x="214" y="50" width="196" height="20" rx="0"/>
<text x="264" y="64" text-anchor="middle" class="s">31</text>
<text x="362" y="64" text-anchor="middle" class="s">Sales</text>
<rect class="bx" x="214" y="70" width="196" height="20" rx="0"/>
<text x="264" y="84" text-anchor="middle" class="s">33</text>
<text x="362" y="84" text-anchor="middle" class="s">Engineering</text>
<rect class="bx" x="214" y="90" width="196" height="20" rx="0"/>
<text x="264" y="104" text-anchor="middle" class="s">34</text>
<text x="362" y="104" text-anchor="middle" class="s">Clerical</text>
<rect class="bxw" x="214" y="110" width="196" height="20" rx="0"/>
<text x="264" y="124" text-anchor="middle" class="s">35</text>
<text x="362" y="124" text-anchor="middle" class="s">Marketing</text>
<path class="gr" d="M314,30V130"/>
<path class="la" d="M200,60L214,60"/>
<path class="la" d="M200,80L214,80"/>
<path class="la" d="M200,100L214,80"/>
<path class="la" d="M200,120L214,100"/>
<path class="la" d="M200,140L214,100"/>
<text x="105" y="186" text-anchor="middle" class="s wa">Williams: no match</text>
<text x="312" y="146" text-anchor="middle" class="s wa">Marketing: no match</text>
<path class="la" d="M210,196V214" marker-end="url(#d177a1)"/>
<text x="224" y="210" class="s ac">INNER JOIN ON DepartmentID</text>
<rect class="bxo" x="60" y="222" width="310" height="20" rx="3"/>
<text x="105" y="236" text-anchor="middle" class="s">LastName</text>
<text x="200" y="236" text-anchor="middle" class="s">DepartmentID</text>
<text x="310" y="236" text-anchor="middle" class="s">DepartmentName</text>
<rect class="bx" x="60" y="242" width="310" height="20" rx="0"/>
<text x="105" y="256" text-anchor="middle" class="s">Rafferty</text>
<text x="200" y="256" text-anchor="middle" class="s">31</text>
<text x="310" y="256" text-anchor="middle" class="s">Sales</text>
<rect class="bx" x="60" y="262" width="310" height="20" rx="0"/>
<text x="105" y="276" text-anchor="middle" class="s">Jones</text>
<text x="200" y="276" text-anchor="middle" class="s">33</text>
<text x="310" y="276" text-anchor="middle" class="s">Engineering</text>
<rect class="bx" x="60" y="282" width="310" height="20" rx="0"/>
<text x="105" y="296" text-anchor="middle" class="s">Heisenberg</text>
<text x="200" y="296" text-anchor="middle" class="s">33</text>
<text x="310" y="296" text-anchor="middle" class="s">Engineering</text>
<rect class="bx" x="60" y="302" width="310" height="20" rx="0"/>
<text x="105" y="316" text-anchor="middle" class="s">Robinson</text>
<text x="200" y="316" text-anchor="middle" class="s">34</text>
<text x="310" y="316" text-anchor="middle" class="s">Clerical</text>
<rect class="bx" x="60" y="322" width="310" height="20" rx="0"/>
<text x="105" y="336" text-anchor="middle" class="s">Smith</text>
<text x="200" y="336" text-anchor="middle" class="s">34</text>
<text x="310" y="336" text-anchor="middle" class="s">Clerical</text>
<path class="gr" d="M150,222V342"/>
<path class="gr" d="M250,222V342"/>
<text x="210" y="360" text-anchor="middle" class="s ok">5 rows: each match is one stitched row</text>
</svg>
<figcaption>Wikipedia's example tables: every pair of rows with equal DepartmentID becomes one result row; Williams and Marketing match nothing and drop out.</figcaption>
</figure>

## Deep reads

### Source 1: Wikipedia — Join (SQL)
**URL:** https://en.wikipedia.org/wiki/Join_(SQL)
- "A **join** clause in the Structured Query Language (SQL) combines columns from one or more tables into a new table."
- "Informally, a join stitches two tables and puts on the same row records with matching fields."
- "There are several variants of `JOIN`: `INNER`, `LEFT OUTER`, `RIGHT OUTER`, `FULL OUTER`, `CROSS`, and others."
- "Actual SQL implementations normally use other approaches, such as hash joins or sort-merge joins, since computing the Cartesian product is slower."
- "Three fundamental algorithms for performing a binary join operation exist: nested loop join, sort-merge join and hash join."
- Self-join section: "A self-join is joining a table to itself..."
- Tuple order: "join functions commutatively and associatively" - join order does not change the result, but it changes the cost.

### Source 2: freeCodeCamp — SQL Joins Tutorial
**URL:** https://www.freecodecamp.org/news/sql-joins-tutorial/
- "SQL joins allow our relational database management systems to be, well, *relational*."
- "A **join** is an operation that combines two rows together into one row."
- "`INNER JOIN` only returns rows where the join condition is true."
- "`LEFT JOIN` returns all records from the 'left' table. Rows from the 'right' table that don't match the join condition are returned as NULL."
- "`FULL OUTER JOIN` ... returns both the matched rows and the like rows from each table separately."
- "Multiple joins in a row... it's actually quite simple."
- "There's really only two types of joins you need to understand for 99.9% of the use cases you'll come across: `INNER JOIN` and `LEFT JOIN`!"
- "`A left join returns all records from the left hand side table and conditional data from the right hand side`. I only ever use LEFT JOIN and I never use RIGHT JOIN."

<figure class="dg">
<svg viewBox="0 0 420 212" role="img" aria-label="Row counts for each join type on the Employee and Department tables. Inner 5. Left 6, adding Williams with NULL. Right 6, adding NULL with Marketing. Full 7, adding both. Cross 24, every pair of 6 times 4."><title>Row counts for each join type on the Employee and Department tables. Inner 5. Left 6, adding Williams with NULL. Right 6, adding NULL with Marketing. Full 7, adding both. Cross 24, every pair of 6 times 4.</title><desc>The join type decides which unmatched rows survive (filled with NULL); CROSS has no condition and pairs every row with every row.</desc>
<text x="10" y="16" class="s m">rows out: Employee JOIN Department (6, 4 rows)</text>
<text x="64" y="45" text-anchor="end" class="s">INNER</text>
<rect class="bxa" x="72" y="30" width="40" height="20" rx="2"/>
<text x="118" y="45" class="s">5</text>
<text x="150" y="45" class="s m">only the 5 matches</text>
<text x="64" y="75" text-anchor="end" class="s">LEFT</text>
<rect class="bxa" x="72" y="60" width="48" height="20" rx="2"/>
<text x="126" y="75" class="s">6</text>
<text x="150" y="75" class="s m">+ (Williams, NULL)</text>
<text x="64" y="105" text-anchor="end" class="s">RIGHT</text>
<rect class="bxa" x="72" y="90" width="48" height="20" rx="2"/>
<text x="126" y="105" class="s">6</text>
<text x="150" y="105" class="s m">+ (NULL, Marketing)</text>
<text x="64" y="135" text-anchor="end" class="s">FULL</text>
<rect class="bxa" x="72" y="120" width="56" height="20" rx="2"/>
<text x="134" y="135" class="s">7</text>
<text x="150" y="135" class="s m">+ (Williams, NULL)</text>
<text x="150" y="151" class="s m">+ (NULL, Marketing)</text>
<text x="64" y="181" text-anchor="end" class="s">CROSS</text>
<rect class="bxw" x="72" y="166" width="192" height="20" rx="2"/>
<text x="270" y="181" class="s">24</text>
<text x="150" y="204" class="s wa">every pair: 6 × 4</text>
</svg>
<figcaption>The join type decides which unmatched rows survive (filled with NULL); CROSS has no condition and pairs every row with every row.</figcaption>
</figure>

### Source 3: TutorialGateway — SQL JOINS
**URL:** https://www.tutorialgateway.org/sql-joins/
- "The most important feature of SQL Server is Joins, which helps you to combine two or more tables to perform various operations."
- "Without Joins, there is no concept of data normalization because we have to store the entire data in one table."
- "SQL provides six types of joins... INNER JOIN... LEFT OUTER JOIN... RIGHT OUTER JOIN... FULL OUTER JOIN... CROSS JOIN... SELF JOIN"
- "Self join is used to combine the table with itself."
- "Non-Equi, Semi-joins, and anti-joins are the advanced concepts."
- "Semi-join type returns the records from one table only. These records should have a matching record in the second table."
- "Anti-join is the exact opposite of a semi-join."

<figure class="dg">
<svg viewBox="0 0 420 268" role="img" aria-label="Department rows with their employee counts: Sales 1, Engineering 2, Clerical 2, Marketing 0. An inner join gives 5 rows with Engineering and Clerical twice. A semi-join gives Sales, Engineering, Clerical once each. An anti-join gives only Marketing."><title>Department rows with their employee counts: Sales 1, Engineering 2, Clerical 2, Marketing 0. An inner join gives 5 rows with Engineering and Clerical twice. A semi-join gives Sales, Engineering, Clerical once each. An anti-join gives only Marketing.</title><desc>A semi-join keeps each department that has a match, once; an anti-join keeps the ones with none; an inner join repeats a row per match.</desc>
<defs><marker id="d177c1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="d177c2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text x="100" y="24" text-anchor="middle" class="s m">Department</text>
<rect class="bxa" x="10" y="30" width="180" height="20" rx="3"/>
<text x="60" y="44" text-anchor="middle" class="s">Department</text>
<text x="150" y="44" text-anchor="middle" class="s">employees</text>
<rect class="bx" x="10" y="50" width="180" height="20" rx="0"/>
<text x="60" y="64" text-anchor="middle" class="s">Sales</text>
<text x="150" y="64" text-anchor="middle" class="s">1</text>
<rect class="bx" x="10" y="70" width="180" height="20" rx="0"/>
<text x="60" y="84" text-anchor="middle" class="s">Engineering</text>
<text x="150" y="84" text-anchor="middle" class="s">2</text>
<rect class="bx" x="10" y="90" width="180" height="20" rx="0"/>
<text x="60" y="104" text-anchor="middle" class="s">Clerical</text>
<text x="150" y="104" text-anchor="middle" class="s">2</text>
<rect class="bxw" x="10" y="110" width="180" height="20" rx="0"/>
<text x="60" y="124" text-anchor="middle" class="s">Marketing</text>
<text x="150" y="124" text-anchor="middle" class="s">0</text>
<path class="gr" d="M110,30V130"/>
<text x="323" y="18" text-anchor="middle" class="s m">INNER JOIN</text>
<rect class="bxa" x="236" y="26" width="174" height="20" rx="0"/>
<text x="323" y="40" text-anchor="middle" class="s">Sales</text>
<rect class="bxa" x="236" y="46" width="174" height="20" rx="0"/>
<text x="323" y="60" text-anchor="middle" class="s">Engineering</text>
<rect class="bxa" x="236" y="66" width="174" height="20" rx="0"/>
<text x="323" y="80" text-anchor="middle" class="s">Engineering</text>
<rect class="bxa" x="236" y="86" width="174" height="20" rx="0"/>
<text x="323" y="100" text-anchor="middle" class="s">Clerical</text>
<rect class="bxa" x="236" y="106" width="174" height="20" rx="0"/>
<text x="323" y="120" text-anchor="middle" class="s">Clerical</text>
<text x="323" y="142" text-anchor="middle" class="s ac">5 rows, repeats</text>
<text x="110" y="170" text-anchor="middle" class="s ok">semi-join (EXISTS)</text>
<rect class="bxo" x="30" y="178" width="160" height="20" rx="0"/>
<text x="110" y="192" text-anchor="middle" class="s">Sales</text>
<rect class="bxo" x="30" y="198" width="160" height="20" rx="0"/>
<text x="110" y="212" text-anchor="middle" class="s">Engineering</text>
<rect class="bxo" x="30" y="218" width="160" height="20" rx="0"/>
<text x="110" y="232" text-anchor="middle" class="s">Clerical</text>
<text x="110" y="256" text-anchor="middle" class="s ok">3 rows, each once</text>
<text x="323" y="170" text-anchor="middle" class="s wa">anti-join (NOT EXISTS)</text>
<rect class="bxw" x="243" y="178" width="160" height="20" rx="0"/>
<text x="323" y="192" text-anchor="middle" class="s">Marketing</text>
<text x="323" y="216" text-anchor="middle" class="s wa">1 row: no match</text>
<path class="lo" d="M110,132V156" marker-end="url(#d177c1)"/>
<path class="lw dash" d="M192,120L300,156" marker-end="url(#d177c2)"/>
</svg>
<figcaption>A semi-join keeps each department that has a match, once; an anti-join keeps the ones with none; an inner join repeats a row per match.</figcaption>
</figure>

## The single fact

**A join is the stitching operation of SQL: it takes two tables, runs them against a join condition, and puts the matching records on the same row - usually combining rows from a parent table and a child table that were separated by the join key, and the choose of INNER JOIN or LEFT JOIN decides whether unmatched rows vanish or show up with NULL.**

## What is still missing

- The join algorithms themselves (nested loop, hash join, merge join) and the query plan that selects them - next node is "Join algorithms, subqueries vs joins, self-joins".
- Subqueries vs joins - when one is cheaper than the other.
- The join condition semantics (equality pivot, self-join ambivalence, ON vs WHERE) covered in later SQL nodes.
- A full worked example with a real SQL engine is outside the scope of the node.

## Next targets

- Item 179: "Join algorithms, subqueries vs joins, self-joins" (join algorithms in the query plan: nested loop, hash join, merge join, subqueries as alternatives to joins, self-join execution)
- Item 180: "WITH clauses and CTEs" (the WITH clause, common table expressions, recursion)
