# 177 — Tables and relational shape

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

The first leaf of the SQL-for-ML chapter is the oldest shape in data: the table. Before a model reads data, before a report reads a model, the data is a table — rows and columns — and every relational system speaks that language. The definition is simple enough to read in one sentence from Wikipedia: "A relational database (RDB) is a database based on the relational model of data, as proposed by E. F. Codd in 1970," with an RDBMS a system that "stores data in a structured format using rows and columns." The relational model that makes this possible was "an approach to managing data using a structure and language consistent with first-order predicate logic, first described in 1969 by English computer scientist Edgar F. Codd, where all data are represented in terms of tuples, grouped into relations," and Codd's own presentation rule is what the Wikipedia article on relational databases quotes as the defining behavior: "Present the data to the user as relations (a presentation in tabular form, i.e. as a collection of tables with each table consisting of a set of rows and columns)." The language used to move in and out of that shape is SQL, which Wikipedia calls "a domain-specific language used to manage data, especially in a relational database management system (RDBMS)," introduced in the 1970s as "one of the first commercial languages to use Edgar F. Codd's relational model." SQL is classified by Wikipedia into "data query language (DQL), data definition language (DDL), data control language (DCL), and data manipulation language (DML)," which is the statement vocabulary a data practitioner uses to build, fill, filter, and guard a table. On the Python side, the relational table becomes a Python object through the standard library: sqlite3 provides "an SQL interface compliant with the DB-API 2.0 specification described by PEP 249," where SQLite is "a C library that provides a lightweight disk-based database that doesn't require a separate server process and allows accessing the database using a nonstandard variant of the SQL query language." The construction is exact: "call sqlite3.connect() to create a connection to the database," "call con.cursor() to create the Cursor," and "for simplicity, we can just use column names in the table declaration." The report's relatable structure is: a table is a two-dimensional structure of rows and columns; its shape comes from the schema (column names and types, which sqlite3's CREATE TABLE defines); it is spoken to with SQL, whose classification into DDL/DML/DQL/DCL covers creation, movement, query, and access; and it is the bridge between on-disk data and in-memory Python ML, because the same table-shape is what pandas reads and what a model consumes. The house-price branch will read every required dataset with that bridge in mind: data lives in tables before it ever reaches a DataFrame.

<figure class="dg">
<svg viewBox="0 0 400 234" role="img" aria-label="The CREATE TABLE statement names four columns id, area, rooms, price. The house table holds 3 rows. One row is one tuple, one house. One column such as price is one attribute. The table is a relation of shape 3 rows by 4 columns."><title>The CREATE TABLE statement names four columns id, area, rooms, price. The house table holds 3 rows. One row is one tuple, one house. One column such as price is one attribute. The table is a relation of shape 3 rows by 4 columns.</title><desc>The schema fixes the columns; each row is one tuple; the whole table is a relation of 3 rows × 4 columns.</desc>
<defs><marker id="d176a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text x="200" y="20" text-anchor="middle" class="s mono ac">CREATE TABLE house(id, area, rooms, price)</text>
<path class="la" d="M140,26V46" marker-end="url(#d176a1)"/>
<text x="146" y="42" class="s m">schema: names the columns</text>
<rect class="bxa" x="20" y="50" width="240" height="24" rx="3"/>
<text x="40" y="68" text-anchor="middle" class="s">id</text>
<text x="90" y="68" text-anchor="middle" class="s">area</text>
<text x="150" y="68" text-anchor="middle" class="s">rooms</text>
<text x="220" y="68" text-anchor="middle" class="s">price</text>
<rect class="bx" x="20" y="74" width="240" height="24" rx="0"/>
<text x="40" y="92" text-anchor="middle" class="s">1</text>
<text x="90" y="92" text-anchor="middle" class="s">1200</text>
<text x="150" y="92" text-anchor="middle" class="s">3</text>
<text x="220" y="92" text-anchor="middle" class="s">250000</text>
<rect class="bxo" x="20" y="98" width="240" height="24" rx="0"/>
<text x="40" y="116" text-anchor="middle" class="s">2</text>
<text x="90" y="116" text-anchor="middle" class="s">800</text>
<text x="150" y="116" text-anchor="middle" class="s">2</text>
<text x="220" y="116" text-anchor="middle" class="s">160000</text>
<rect class="bx" x="20" y="122" width="240" height="24" rx="0"/>
<text x="40" y="140" text-anchor="middle" class="s">3</text>
<text x="90" y="140" text-anchor="middle" class="s">1500</text>
<text x="150" y="140" text-anchor="middle" class="s">4</text>
<text x="220" y="140" text-anchor="middle" class="s">320000</text>
<path class="gr" d="M60,50V146"/>
<path class="gr" d="M120,50V146"/>
<path class="gr" d="M180,50V146"/>
<rect class="bxw" x="182" y="46" width="76" height="104" rx="4" fill="none"/>
<text x="220" y="168" text-anchor="middle" class="s wa">one column =</text>
<text x="220" y="184" text-anchor="middle" class="s wa">one attribute</text>
<path class="lo" d="M272,110H310"/>
<text x="316" y="106" class="s ok">one row =</text>
<text x="316" y="122" class="s ok">one tuple</text>
<text x="316" y="138" class="s m">(one house)</text>
<rect class="bx" x="20" y="198" width="360" height="26" rx="4"/>
<text x="200" y="216" text-anchor="middle" class="s">relation = set of rows; shape 3 rows × 4 columns</text>
</svg>
<figcaption>The schema fixes the columns; each row is one tuple; the whole table is a relation of 3 rows × 4 columns.</figcaption>
</figure>

## Deep reads

### Source 1: Wikipedia — Relational database
**URL:** https://en.wikipedia.org/wiki/Relational_database
- "A relational database (RDB) is a database based on the relational model of data, as proposed by E. F. Codd in 1970."
- "A Relational Database Management System (RDBMS) is a type of database management system that stores data in a structured format using rows and columns."
- "Many relational database systems are equipped with the option of using SQL (Structured Query Language) for querying and updating the database."
- "The concept of relational database was defined by E. F. Codd at IBM in 1970."
- "Present the data to the user as relations (a presentation in tabular form, i.e. as a collection of tables with each table consisting of a set of rows and columns)."
- "The first system sold as an RDBMS was Multics Relational Data Store (June 1976). Oracle was released in 1979 by Relational Software, now Oracle Corporation."
- "Examples of an RDBMS include IBM Db2, SAP Sybase ASE, and Informix."

### Source 2: Wikipedia — SQL
**URL:** https://en.wikipedia.org/wiki/SQL
- "Structured Query Language (SQL) is a domain-specific language used to manage data, especially in a relational database management system (RDBMS)."
- "Originally based upon relational algebra and tuple relational calculus, SQL consists of many types of statements, which may be informally classed as sublanguages, commonly: data query language (DQL), data definition language (DDL), data control language (DCL), and data manipulation language (DML)."
- "The scope of SQL includes data query, data manipulation (insert, update, and delete), data definition (schema creation and modification), and data access control."
- "SQL was one of the first commercial languages to use Edgar F. Codd's relational model."
- "SQL became a standard of the American National Standards Institute (ANSI) in 1986 and of the International Organization for Standardization (ISO) in 1987."

<figure class="dg">
<svg viewBox="0 0 400 276" role="img" aria-label="DDL CREATE TABLE makes an empty table with 4 columns. DML INSERT fills it: three inserts give 3 rows. DQL SELECT price where rooms equals 3 reads one row, 250000. DCL GRANT controls who may run these; SQLite has no GRANT."><title>DDL CREATE TABLE makes an empty table with 4 columns. DML INSERT fills it: three inserts give 3 rows. DQL SELECT price where rooms equals 3 reads one row, 250000. DCL GRANT controls who may run these; SQLite has no GRANT.</title><desc>The four SQL sublanguages on one table: DDL builds the shape, DML fills it, DQL reads it, DCL guards it.</desc>
<defs><marker id="d176c1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="10" y="10" width="380" height="50" rx="4"/>
<text x="22" y="30" class="h">DDL</text>
<text x="64" y="30" class="s mono">CREATE TABLE house(id, area, rooms, price)</text>
<text x="64" y="50" class="s m">makes the shape: 4 columns, 0 rows</text>
<path class="ln" d="M200,60V78" marker-end="url(#d176c1)"/>
<rect class="bxa" x="10" y="80" width="380" height="50" rx="4"/>
<text x="22" y="100" class="h">DML</text>
<text x="64" y="100" class="s mono">INSERT INTO house VALUES (1,1200,3,250000)</text>
<text x="64" y="120" class="s m">fills rows: 3 INSERTs → 3 rows</text>
<path class="ln" d="M200,130V148" marker-end="url(#d176c1)"/>
<rect class="bxo" x="10" y="150" width="380" height="50" rx="4"/>
<text x="22" y="170" class="h">DQL</text>
<text x="64" y="170" class="s mono">SELECT price FROM house WHERE rooms = 3</text>
<text x="64" y="190" class="s m">reads, changes nothing → [(250000,)]</text>
<rect class="bx" x="10" y="216" width="380" height="50" rx="4"/>
<path class="ln dash" d="M10,216H390"/>
<text x="22" y="236" class="h">DCL</text>
<text x="64" y="236" class="s mono">GRANT SELECT ON house TO ana</text>
<text x="64" y="256" class="s m">who may run them (SQLite has no GRANT)</text>
</svg>
<figcaption>The four SQL sublanguages on one table: DDL builds the shape, DML fills it, DQL reads it, DCL guards it.</figcaption>
</figure>

### Source 3: Python docs — sqlite3 DB-API 2.0 interface for SQLite databases
**URL:** https://docs.python.org/3/library/sqlite3.html
- "SQLite is a C library that provides a lightweight disk-based database that doesn't require a separate server process and allows accessing the database using a nonstandard variant of the SQL query language."
- "The sqlite3 module was written by Gerhard Häring. It provides an SQL interface compliant with the DB-API 2.0 specification described by PEP 249."
- "Call sqlite3.connect() to create a connection to the database tutorial.db in the current working directory, implicitly creating it if it does not exist."
- "In order to execute SQL statements and fetch results from SQL queries, we will need to use a database cursor. Call con.cursor() to create the Cursor."
- "Now that we've got a database connection and a cursor, we can create a database table movie with columns for title, release year, and review score."

<figure class="dg">
<svg viewBox="0 0 400 335" role="img" aria-label="From disk to Python: house.db, sqlite3.connect gives a connection, con.cursor gives a cursor, execute SELECT star and fetchall gives a list of 3 tuples, and pandas read_sql gives a DataFrame of shape 3 by 4."><title>From disk to Python: house.db, sqlite3.connect gives a connection, con.cursor gives a cursor, execute SELECT star and fetchall gives a list of 3 tuples, and pandas read_sql gives a DataFrame of shape 3 by 4.</title><desc>sqlite3 turns the table on disk into Python: a connection, a cursor, rows as tuples, and the same 3 × 4 shape in pandas.</desc>
<defs><marker id="d176b1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="10" width="360" height="27" rx="4"/>
<text x="30" y="29" class="s mono">house.db  (file on disk)</text>
<path class="ln" d="M110,37V51" marker-end="url(#d176b1)"/>
<rect class="bxa" x="20" y="53" width="290" height="27" rx="4"/>
<text x="30" y="72" class="s mono">con = sqlite3.connect("house.db")</text>
<text x="318" y="70.5" class="s m">connection</text>
<path class="ln" d="M110,80V94" marker-end="url(#d176b1)"/>
<rect class="bxa" x="20" y="96" width="290" height="27" rx="4"/>
<text x="30" y="115" class="s mono">cur = con.cursor()</text>
<text x="318" y="113.5" class="s m">cursor</text>
<path class="ln" d="M110,123V137" marker-end="url(#d176b1)"/>
<rect class="bxa" x="20" y="139" width="360" height="44" rx="4"/>
<text x="30" y="158" class="s mono">cur.execute("SELECT * FROM house")</text>
<text x="30" y="175" class="s mono">.fetchall()</text>
<path class="ln" d="M110,183V197" marker-end="url(#d176b1)"/>
<rect class="bxo" x="20" y="199" width="290" height="61" rx="4"/>
<text x="30" y="218" class="s mono">[(1, 1200, 3, 250000),</text>
<text x="30" y="235" class="s mono"> (2, 800, 2, 160000),</text>
<text x="30" y="252" class="s mono"> (3, 1500, 4, 320000)]</text>
<text x="318" y="233.5" class="s m">3 tuples</text>
<path class="ln" d="M110,260V274" marker-end="url(#d176b1)"/>
<rect class="bxo" x="20" y="276" width="360" height="27" rx="4"/>
<text x="30" y="295" class="s mono">df = pd.read_sql("SELECT * FROM house", con)</text>
<text x="200" y="323" text-anchor="middle" class="s ok">DataFrame: 3 rows × 4 columns, the same shape</text>
</svg>
<figcaption>sqlite3 turns the table on disk into Python: a connection, a cursor, rows as tuples, and the same 3 × 4 shape in pandas.</figcaption>
</figure>

## The single fact

**A table is a two-dimensional structure of rows and columns, defined by a schema of column names and types, spoken to with SQL (DQL/DDL/DCL/DML), and carried from disk to Python through the same DB-API 2.0 interface that SQLite uses — the relational shape is the bridge between everything that is stored and everything that is computed on data.**

## What is still missing

- The SQL schema details: primary keys, foreign keys, normalization, and constraints are not in the three sources above — the CREATE TABLE statement defines the first shapes, but the full key vocabulary belongs to a later leaf.
- A worked SQLite example with joins is not in the notebook; the sqlite3 tutorial on the Python docs page covers joins but is not quoted here, only the CREATE TABLE construction is.
- A comparison of pandas' DataFrame as a relational table is a claim this report makes by inference — the exact DataFrame-vs-table comparison is in a later leaf.

## Next targets

- Item 178: "Joins as stitching data" (the SQL join mechanics)
- Item 179: "Aggregates and grouping" (SQL GROUP BY, the aggregates) — whatever follows this node in the ledger
