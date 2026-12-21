# 179 — Join algorithms, subqueries vs joins, self-joins

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

The join clause is declarative — the user writes `INNER JOIN` and asks for data, but the database picks the algorithm. A query optimizer has two "basic freedoms": join order, which "does not change the final result set... however [has] an enormous impact on the cost", and join method, "given two tables and a join condition, multiple algorithms can produce the result set". The three fundamental ones are nested loop join, sort-merge join, and hash join, and each wins under different conditions, which makes the query plan the thing that actually measures the join's cost. Wikipedia also names the plan shapes (left-deep, right-deep, bushy) and the join index types used by Oracle and Teradata. dbSchema illustrates all three algorithms with EXPLAIN output sequences: a nested loop "takes the rows of one side one by one and, for each, finds its matches on the other side. It wins when one side has few rows, ideally found through an index" — the example is a single customer fetched through the primary key index into five orders. A hash join "reads the smaller side once into a hash table, keyed by the join column, and then reads the bigger side once, looking each row up" — the planner builds the hash from customers first. A merge join "reads both sides in the order of the join column and pairs them in one pass. It wins when both sides come sorted already, as indexes deliver them" — two index scans delivering rows sorted by order_id. The subquery side of the node is the second question: does the join run the same when the writer says `IN (SELECT ...)`? TechMixing says optimizers frequently rewrite the subquery into a join, "so the execution plan can look identical", and that correlated subqueries run once per outer row and cost CPU, logical reads, and time. The EXISTS path "stops at the first match" and is the case where the subquery is faster, while `IN` may convert into a semi-join. Self-join is the last layer: Wikipedia defines it as "joining a table to itself", using aliases for both copies, the canonical example being employees matched by country with a filter `F.EmployeeID < S.EmployeeID` to prevent duplicate pairings. From these the report states: joins are the stitching operation, the planner picks the physical algorithm, the subquery is usually just a rewrite, and the self-join joins a table to itself.

<figure class="dg">
<svg viewBox="0 0 420 342" role="img" aria-label="Hash join on a small example. Build: the 3 customers go into a hash table keyed by id. Probe: each of the 5 orders looks up its cust_id once. Result: 10 Ben, 11 Ana, 12 Ben, 13 Cai, 14 Ben. A nested loop with no index does 3 times 5 equals 15 checks; the hash join does 3 inserts plus 5 lookups."><title>Hash join on a small example. Build: the 3 customers go into a hash table keyed by id. Probe: each of the 5 orders looks up its cust_id once. Result: 10 Ben, 11 Ana, 12 Ben, 13 Cai, 14 Ben. A nested loop with no index does 3 times 5 equals 15 checks; the hash join does 3 inserts plus 5 lookups.</title><desc>Hash join: read the smaller side once into a hash table, then read the bigger side once and look each row up (toy tables; a nested loop wins instead when an index finds the few rows).</desc>
<defs><marker id="d178a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d178a3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text x="205" y="20" text-anchor="middle" class="s m">customers (smaller)</text>
<rect class="bxa" x="155" y="26" width="100" height="20" rx="3"/>
<text x="175" y="40" text-anchor="middle" class="s">id</text>
<text x="225" y="40" text-anchor="middle" class="s">name</text>
<rect class="bx" x="155" y="46" width="100" height="20" rx="0"/>
<text x="175" y="60" text-anchor="middle" class="s">1</text>
<text x="225" y="60" text-anchor="middle" class="s">Ana</text>
<rect class="bx" x="155" y="66" width="100" height="20" rx="0"/>
<text x="175" y="80" text-anchor="middle" class="s">2</text>
<text x="225" y="80" text-anchor="middle" class="s">Ben</text>
<rect class="bx" x="155" y="86" width="100" height="20" rx="0"/>
<text x="175" y="100" text-anchor="middle" class="s">3</text>
<text x="225" y="100" text-anchor="middle" class="s">Cai</text>
<path class="gr" d="M195,26V106"/>
<path class="la" d="M205,108V128" marker-end="url(#d178a2)"/>
<text x="213" y="123" class="s ac">1. build</text>
<rect class="bxa" x="155" y="132" width="100" height="22" rx="3"/>
<text x="205" y="147" text-anchor="middle" class="s">1 → Ana</text>
<rect class="bxa" x="155" y="158" width="100" height="22" rx="3"/>
<text x="205" y="173" text-anchor="middle" class="s">2 → Ben</text>
<rect class="bxa" x="155" y="184" width="100" height="22" rx="3"/>
<text x="205" y="199" text-anchor="middle" class="s">3 → Cai</text>
<text x="205" y="222" text-anchor="middle" class="s m">hash table on id</text>
<text x="75" y="106" text-anchor="middle" class="s m">orders (scan once)</text>
<rect class="bxa" x="10" y="112" width="130" height="20" rx="3"/>
<text x="45" y="126" text-anchor="middle" class="s">order_id</text>
<text x="110" y="126" text-anchor="middle" class="s">cust_id</text>
<rect class="bx" x="10" y="132" width="130" height="20" rx="0"/>
<text x="45" y="146" text-anchor="middle" class="s">10</text>
<text x="110" y="146" text-anchor="middle" class="s">2</text>
<rect class="bx" x="10" y="152" width="130" height="20" rx="0"/>
<text x="45" y="166" text-anchor="middle" class="s">11</text>
<text x="110" y="166" text-anchor="middle" class="s">1</text>
<rect class="bx" x="10" y="172" width="130" height="20" rx="0"/>
<text x="45" y="186" text-anchor="middle" class="s">12</text>
<text x="110" y="186" text-anchor="middle" class="s">2</text>
<rect class="bx" x="10" y="192" width="130" height="20" rx="0"/>
<text x="45" y="206" text-anchor="middle" class="s">13</text>
<text x="110" y="206" text-anchor="middle" class="s">3</text>
<rect class="bx" x="10" y="212" width="130" height="20" rx="0"/>
<text x="45" y="226" text-anchor="middle" class="s">14</text>
<text x="110" y="226" text-anchor="middle" class="s">2</text>
<path class="gr" d="M80,112V232"/>
<path class="ln" d="M140,142L153,169"/>
<path class="ln" d="M140,162L153,143"/>
<path class="ln" d="M140,182L153,169"/>
<path class="ln" d="M140,202L153,195"/>
<path class="ln" d="M140,222L153,169"/>
<text x="75" y="248" text-anchor="middle" class="s ac">2. probe</text>
<text x="350" y="106" text-anchor="middle" class="s m">result</text>
<rect class="bxo" x="290" y="112" width="120" height="20" rx="3"/>
<text x="325" y="126" text-anchor="middle" class="s">order_id</text>
<text x="385" y="126" text-anchor="middle" class="s">name</text>
<rect class="bx" x="290" y="132" width="120" height="20" rx="0"/>
<text x="325" y="146" text-anchor="middle" class="s">10</text>
<text x="385" y="146" text-anchor="middle" class="s">Ben</text>
<rect class="bx" x="290" y="152" width="120" height="20" rx="0"/>
<text x="325" y="166" text-anchor="middle" class="s">11</text>
<text x="385" y="166" text-anchor="middle" class="s">Ana</text>
<rect class="bx" x="290" y="172" width="120" height="20" rx="0"/>
<text x="325" y="186" text-anchor="middle" class="s">12</text>
<text x="385" y="186" text-anchor="middle" class="s">Ben</text>
<rect class="bx" x="290" y="192" width="120" height="20" rx="0"/>
<text x="325" y="206" text-anchor="middle" class="s">13</text>
<text x="385" y="206" text-anchor="middle" class="s">Cai</text>
<rect class="bx" x="290" y="212" width="120" height="20" rx="0"/>
<text x="325" y="226" text-anchor="middle" class="s">14</text>
<text x="385" y="226" text-anchor="middle" class="s">Ben</text>
<path class="gr" d="M360,112V232"/>
<path class="lo" d="M257,169H286" marker-end="url(#d178a3)"/>
<text x="10" y="274" class="s m">work to find the 5 matches:</text>
<text x="140" y="299" text-anchor="end" class="s">nested loop</text>
<rect class="bxw" x="150" y="284" width="150" height="20" rx="2"/>
<text x="306" y="299" class="s wa">3×5 = 15 checks</text>
<text x="140" y="327" text-anchor="end" class="s">hash join</text>
<rect class="bxo" x="150" y="312" width="80" height="20" rx="2"/>
<text x="236" y="327" class="s ok">3 + 5 = 8 steps</text>
</svg>
<figcaption>Hash join: read the smaller side once into a hash table, then read the bigger side once and look each row up (toy tables; a nested loop wins instead when an index finds the few rows).</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 420 354" role="img" aria-label="Self-join of the Employee table with itself as F and S on equal Country. Australia has 3 people, Germany 2, United States 1. Country match alone gives 9 plus 4 plus 1 equals 14 rows; adding F.EmployeeID less than S.EmployeeID leaves 4 rows: Rafferty with Jones, Rafferty with Heisenberg, Jones with Heisenberg, Smith with Williams."><title>Self-join of the Employee table with itself as F and S on equal Country. Australia has 3 people, Germany 2, United States 1. Country match alone gives 9 plus 4 plus 1 equals 14 rows; adding F.EmployeeID less than S.EmployeeID leaves 4 rows: Rafferty with Jones, Rafferty with Heisenberg, Jones with Heisenberg, Smith with Williams.</title><desc>Wikipedia's self-join: the same table read as F and S; the EmployeeID filter keeps each pair of colleagues once (ID = EmployeeID).</desc>
<text x="210" y="20" text-anchor="middle" class="s m">Employee, read twice: as F and as S</text>
<rect class="bxa" x="66" y="26" width="288" height="20" rx="3"/>
<text x="110" y="40" text-anchor="middle" class="s">EmployeeID</text>
<text x="199" y="40" text-anchor="middle" class="s">LastName</text>
<text x="299" y="40" text-anchor="middle" class="s">Country</text>
<rect class="bxa" x="66" y="46" width="288" height="20" rx="0"/>
<text x="110" y="60" text-anchor="middle" class="s">123</text>
<text x="199" y="60" text-anchor="middle" class="s">Rafferty</text>
<text x="299" y="60" text-anchor="middle" class="s">Australia</text>
<rect class="bxa" x="66" y="66" width="288" height="20" rx="0"/>
<text x="110" y="80" text-anchor="middle" class="s">124</text>
<text x="199" y="80" text-anchor="middle" class="s">Jones</text>
<text x="299" y="80" text-anchor="middle" class="s">Australia</text>
<rect class="bxa" x="66" y="86" width="288" height="20" rx="0"/>
<text x="110" y="100" text-anchor="middle" class="s">145</text>
<text x="199" y="100" text-anchor="middle" class="s">Heisenberg</text>
<text x="299" y="100" text-anchor="middle" class="s">Australia</text>
<rect class="bx" x="66" y="106" width="288" height="20" rx="0"/>
<text x="110" y="120" text-anchor="middle" class="s">201</text>
<text x="199" y="120" text-anchor="middle" class="s">Robinson</text>
<text x="299" y="120" text-anchor="middle" class="s">United States</text>
<rect class="bxo" x="66" y="126" width="288" height="20" rx="0"/>
<text x="110" y="140" text-anchor="middle" class="s">305</text>
<text x="199" y="140" text-anchor="middle" class="s">Smith</text>
<text x="299" y="140" text-anchor="middle" class="s">Germany</text>
<rect class="bxo" x="66" y="146" width="288" height="20" rx="0"/>
<text x="110" y="160" text-anchor="middle" class="s">306</text>
<text x="199" y="160" text-anchor="middle" class="s">Williams</text>
<text x="299" y="160" text-anchor="middle" class="s">Germany</text>
<path class="gr" d="M154,26V166"/>
<path class="gr" d="M244,26V166"/>
<text x="10" y="190" class="s">ON F.Country = S.Country alone:</text>
<text x="410" y="190" text-anchor="end" class="s wa">9 + 4 + 1 = 14 rows</text>
<text x="10" y="208" class="s">AND F.EmployeeID &lt; S.EmployeeID:</text>
<text x="410" y="208" text-anchor="end" class="s ok">3 + 1 + 0 = 4 rows</text>
<text x="210" y="228" text-anchor="middle" class="s m">the &lt; drops self-pairs and mirror pairs</text>
<rect class="bxo" x="17" y="244" width="386" height="20" rx="3"/>
<text x="43" y="258" text-anchor="middle" class="s">F.ID</text>
<text x="114" y="258" text-anchor="middle" class="s">F.LastName</text>
<text x="185" y="258" text-anchor="middle" class="s">S.ID</text>
<text x="261" y="258" text-anchor="middle" class="s">S.LastName</text>
<text x="357" y="258" text-anchor="middle" class="s">Country</text>
<rect class="bxa" x="17" y="264" width="386" height="20" rx="0"/>
<text x="43" y="278" text-anchor="middle" class="s">123</text>
<text x="114" y="278" text-anchor="middle" class="s">Rafferty</text>
<text x="185" y="278" text-anchor="middle" class="s">124</text>
<text x="261" y="278" text-anchor="middle" class="s">Jones</text>
<text x="357" y="278" text-anchor="middle" class="s">Australia</text>
<rect class="bxa" x="17" y="284" width="386" height="20" rx="0"/>
<text x="43" y="298" text-anchor="middle" class="s">123</text>
<text x="114" y="298" text-anchor="middle" class="s">Rafferty</text>
<text x="185" y="298" text-anchor="middle" class="s">145</text>
<text x="261" y="298" text-anchor="middle" class="s">Heisenberg</text>
<text x="357" y="298" text-anchor="middle" class="s">Australia</text>
<rect class="bxa" x="17" y="304" width="386" height="20" rx="0"/>
<text x="43" y="318" text-anchor="middle" class="s">124</text>
<text x="114" y="318" text-anchor="middle" class="s">Jones</text>
<text x="185" y="318" text-anchor="middle" class="s">145</text>
<text x="261" y="318" text-anchor="middle" class="s">Heisenberg</text>
<text x="357" y="318" text-anchor="middle" class="s">Australia</text>
<rect class="bxo" x="17" y="324" width="386" height="20" rx="0"/>
<text x="43" y="338" text-anchor="middle" class="s">305</text>
<text x="114" y="338" text-anchor="middle" class="s">Smith</text>
<text x="185" y="338" text-anchor="middle" class="s">306</text>
<text x="261" y="338" text-anchor="middle" class="s">Williams</text>
<text x="357" y="338" text-anchor="middle" class="s">Germany</text>
<path class="gr" d="M69,244V344"/>
<path class="gr" d="M159,244V344"/>
<path class="gr" d="M211,244V344"/>
<path class="gr" d="M311,244V344"/>
</svg>
<figcaption>Wikipedia's self-join: the same table read as F and S; the EmployeeID filter keeps each pair of colleagues once (ID = EmployeeID).</figcaption>
</figure>

### Source 2: dbSchema — How a join runs: nested loop, hash join, merge join
**URL:** https://dbschema.com/learn-sql/join-algorithms
- Nested loop: "takes the rows of one side one by one and, for each, finds its matches on the other side. It wins when one side has few rows, ideally found through an index." Example: "The primary key's index finds customer 7, one row, so orders is read only once for her matches."
- Hash join: "reads the smaller side once into a hash table, keyed by the join column, and then reads the bigger side once, looking each row up. It wins when both sides are whole tables without a useful order." Example: "The Hash step under it builds the table from customers, the smaller side; orders is scanned once against it."
- Merge join: "reads both sides in the order of the join column and pairs them in one pass. It wins when both sides come sorted already, as indexes deliver them, and when the answer has to be sorted anyway." Example: "Merge Join over two index scans: orders_pkey and order_items_pkey both deliver the rows sorted by order_id."
- Fallback: "A Nested Loop: each order looks its customer up in customers_pkey. The Memoize step remembers the customers it has already looked up."
- Plans as trees: "The plan of the hash join, in the SQL Editor of DbSchema."

<figure class="dg">
<svg viewBox="0 0 420 370" role="img" aria-label="Merge join of two lists sorted by order_id. orders has 1, 2, 3, 5; order_items has 1 a, 1 b, 2 c, 4 d, 5 e, 5 f. Two pointers move down once; 3 and 4 have no partner. The result is 1 a, 1 b, 2 c, 5 e, 5 f."><title>Merge join of two lists sorted by order_id. orders has 1, 2, 3, 5; order_items has 1 a, 1 b, 2 c, 4 d, 5 e, 5 f. Two pointers move down once; 3 and 4 have no partner. The result is 1 a, 1 b, 2 c, 5 e, 5 f.</title><desc>Merge join: both inputs come sorted (here from their primary key indexes), so two pointers pair them in a single pass.</desc>
<defs><marker id="d178b1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text x="95" y="24" text-anchor="middle" class="s m">orders (orders_pkey)</text>
<rect class="bxa" x="50" y="30" width="90" height="20" rx="3"/>
<text x="95" y="44" text-anchor="middle" class="s">order_id</text>
<rect class="bx" x="50" y="50" width="90" height="20" rx="0"/>
<text x="95" y="64" text-anchor="middle" class="s">1</text>
<rect class="bx" x="50" y="70" width="90" height="20" rx="0"/>
<text x="95" y="84" text-anchor="middle" class="s">2</text>
<rect class="bxw" x="50" y="90" width="90" height="20" rx="0"/>
<text x="95" y="104" text-anchor="middle" class="s">3</text>
<rect class="bx" x="50" y="110" width="90" height="20" rx="0"/>
<text x="95" y="124" text-anchor="middle" class="s">5</text>
<text x="310" y="24" text-anchor="middle" class="s m">order_items</text>
<rect class="bxa" x="250" y="30" width="120" height="20" rx="3"/>
<text x="285" y="44" text-anchor="middle" class="s">order_id</text>
<text x="345" y="44" text-anchor="middle" class="s">item</text>
<rect class="bx" x="250" y="50" width="120" height="20" rx="0"/>
<text x="285" y="64" text-anchor="middle" class="s">1</text>
<text x="345" y="64" text-anchor="middle" class="s">a</text>
<rect class="bx" x="250" y="70" width="120" height="20" rx="0"/>
<text x="285" y="84" text-anchor="middle" class="s">1</text>
<text x="345" y="84" text-anchor="middle" class="s">b</text>
<rect class="bx" x="250" y="90" width="120" height="20" rx="0"/>
<text x="285" y="104" text-anchor="middle" class="s">2</text>
<text x="345" y="104" text-anchor="middle" class="s">c</text>
<rect class="bxw" x="250" y="110" width="120" height="20" rx="0"/>
<text x="285" y="124" text-anchor="middle" class="s">4</text>
<text x="345" y="124" text-anchor="middle" class="s">d</text>
<rect class="bx" x="250" y="130" width="120" height="20" rx="0"/>
<text x="285" y="144" text-anchor="middle" class="s">5</text>
<text x="345" y="144" text-anchor="middle" class="s">e</text>
<rect class="bx" x="250" y="150" width="120" height="20" rx="0"/>
<text x="285" y="164" text-anchor="middle" class="s">5</text>
<text x="345" y="164" text-anchor="middle" class="s">f</text>
<path class="gr" d="M320,30V170"/>
<path class="la" d="M140,60L250,60"/>
<path class="la" d="M140,60L250,80"/>
<path class="la" d="M140,80L250,100"/>
<path class="la" d="M140,120L250,140"/>
<path class="la" d="M140,120L250,160"/>
<path class="ln" d="M36,52V128" marker-end="url(#d178b1)"/>
<text x="30" y="64" text-anchor="end" class="s m">p1</text>
<path class="ln" d="M384,52V168" marker-end="url(#d178b1)"/>
<text x="390" y="64" class="s m">p2</text>
<text x="210" y="190" text-anchor="middle" class="s">both sorted by order_id; p1 and p2 only move down</text>
<text x="210" y="208" text-anchor="middle" class="s wa">highlighted: 3 and 4 have no partner, pointer skips</text>
<text x="210" y="224" text-anchor="middle" class="s ok">result: 5 rows in one pass, already sorted</text>
<rect class="bxo" x="150" y="240" width="120" height="20" rx="3"/>
<text x="185" y="254" text-anchor="middle" class="s">order_id</text>
<text x="245" y="254" text-anchor="middle" class="s">item</text>
<rect class="bx" x="150" y="260" width="120" height="20" rx="0"/>
<text x="185" y="274" text-anchor="middle" class="s">1</text>
<text x="245" y="274" text-anchor="middle" class="s">a</text>
<rect class="bx" x="150" y="280" width="120" height="20" rx="0"/>
<text x="185" y="294" text-anchor="middle" class="s">1</text>
<text x="245" y="294" text-anchor="middle" class="s">b</text>
<rect class="bx" x="150" y="300" width="120" height="20" rx="0"/>
<text x="185" y="314" text-anchor="middle" class="s">2</text>
<text x="245" y="314" text-anchor="middle" class="s">c</text>
<rect class="bx" x="150" y="320" width="120" height="20" rx="0"/>
<text x="185" y="334" text-anchor="middle" class="s">5</text>
<text x="245" y="334" text-anchor="middle" class="s">e</text>
<rect class="bx" x="150" y="340" width="120" height="20" rx="0"/>
<text x="185" y="354" text-anchor="middle" class="s">5</text>
<text x="245" y="354" text-anchor="middle" class="s">f</text>
<path class="gr" d="M220,240V360"/>
</svg>
<figcaption>Merge join: both inputs come sorted (here from their primary key indexes), so two pointers pair them in a single pass.</figcaption>
</figure>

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
