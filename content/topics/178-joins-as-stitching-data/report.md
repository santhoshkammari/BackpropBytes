# 178 — Joins as stitching data

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

The very first connection the SQL user makes is a join. Before any join there are separate tables - one thing per entity, linked only by their keys. The join clause is the operation that put them back together. Wikipedia defines it the cleanest way: "A **join** clause in the Structured Query Language (SQL) combines [columns] from one or more [tables] into a new table", and then in discussion terms: "Informally, a join stitches two tables and puts on the same row records with matching fields." That word "stitch" is the whole lesson. The pieces are the join source itself, the join type (inner, left, right, full, cross, self) which decided which table's rows survive, and the join condition which decides which rows match. freeCodeCamp describes the join as the operation that "allow[s] us to reconstruct our separated database tables back into the relationships that power our applications" - "A **join** is an operation that combines two rows together into one row." TutorialGateway puts the statement of result first: "The most important feature of SQL Server is Joins... Without Joins, there is no concept of data normalization because we have to store the entire data in one table." The story is this: a relational database stores facts split across tables. A query needs one row to have both facts. The join stiches them back into one row, using a join condition on a common key. The types decide whether unmatched rows show themselves as NULL, and the condition decides which rows stitch at all. Self joins stitch a table into itself. Multiple joins chain the stitching. The node below this one covers the join algorithms the planner picks to actually run those joins.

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

### Source 3: TutorialGateway — SQL JOINS
**URL:** https://www.tutorialgateway.org/sql-joins/
- "The most important feature of SQL Server is Joins, which helps you to combine two or more tables to perform various operations."
- "Without Joins, there is no concept of data normalization because we have to store the entire data in one table."
- "SQL provides six types of joins... INNER JOIN... LEFT OUTER JOIN... RIGHT OUTER JOIN... FULL OUTER JOIN... CROSS JOIN... SELF JOIN"
- "Self join is used to combine the table with itself."
- "Non-Equi, Semi-joins, and anti-joins are the advanced concepts."
- "Semi-join type returns the records from one table only. These records should have a matching record in the second table."
- "Anti-join is the exact opposite of a semi-join."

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
