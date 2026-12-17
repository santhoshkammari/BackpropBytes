# 177 — Tables and relational shape

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

The first leaf of the SQL-for-ML chapter is the oldest shape in data: the table. Before a model reads data, before a report reads a model, the data is a table — rows and columns — and every relational system speaks that language. The definition is simple enough to read in one sentence from Wikipedia: "A relational database (RDB) is a database based on the relational model of data, as proposed by E. F. Codd in 1970," with an RDBMS a system that "stores data in a structured format using rows and columns." The relational model that makes this possible was "an approach to managing data using a structure and language consistent with first-order predicate logic, first described in 1969 by English computer scientist Edgar F. Codd, where all data are represented in terms of tuples, grouped into relations," and Codd's own presentation rule is what the Wikipedia article on relational databases quotes as the defining behavior: "Present the data to the user as relations (a presentation in tabular form, i.e. as a collection of tables with each table consisting of a set of rows and columns)." The language used to move in and out of that shape is SQL, which Wikipedia calls "a domain-specific language used to manage data, especially in a relational database management system (RDBMS)," introduced in the 1970s as "one of the first commercial languages to use Edgar F. Codd's relational model." SQL is classified by Wikipedia into "data query language (DQL), data definition language (DDL), data control language (DCL), and data manipulation language (DML)," which is the statement vocabulary a data practitioner uses to build, fill, filter, and guard a table. On the Python side, the relational table becomes a Python object through the standard library: sqlite3 provides "an SQL interface compliant with the DB-API 2.0 specification described by PEP 249," where SQLite is "a C library that provides a lightweight disk-based database that doesn't require a separate server process and allows accessing the database using a nonstandard variant of the SQL query language." The construction is exact: "call sqlite3.connect() to create a connection to the database," "call con.cursor() to create the Cursor," and "for simplicity, we can just use column names in the table declaration." The report's relatable structure is: a table is a two-dimensional structure of rows and columns; its shape comes from the schema (column names and types, which sqlite3's CREATE TABLE defines); it is spoken to with SQL, whose classification into DDL/DML/DQL/DCL covers creation, movement, query, and access; and it is the bridge between on-disk data and in-memory Python ML, because the same table-shape is what pandas reads and what a model consumes. The house-price branch will read every required dataset with that bridge in mind: data lives in tables before it ever reaches a DataFrame.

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

### Source 3: Python docs — sqlite3 DB-API 2.0 interface for SQLite databases
**URL:** https://docs.python.org/3/library/sqlite3.html
- "SQLite is a C library that provides a lightweight disk-based database that doesn't require a separate server process and allows accessing the database using a nonstandard variant of the SQL query language."
- "The sqlite3 module was written by Gerhard Häring. It provides an SQL interface compliant with the DB-API 2.0 specification described by PEP 249."
- "Call sqlite3.connect() to create a connection to the database tutorial.db in the current working directory, implicitly creating it if it does not exist."
- "In order to execute SQL statements and fetch results from SQL queries, we will need to use a database cursor. Call con.cursor() to create the Cursor."
- "Now that we've got a database connection and a cursor, we can create a database table movie with columns for title, release year, and review score."

## The single fact

**A table is a two-dimensional structure of rows and columns, defined by a schema of column names and types, spoken to with SQL (DQL/DDL/DCL/DML), and carried from disk to Python through the same DB-API 2.0 interface that SQLite uses — the relational shape is the bridge between everything that is stored and everything that is computed on data.**

## What is still missing

- The SQL schema details: primary keys, foreign keys, normalization, and constraints are not in the three sources above — the CREATE TABLE statement defines the first shapes, but the full key vocabulary belongs to a later leaf.
- A worked SQLite example with joins is not in the notebook; the sqlite3 tutorial on the Python docs page covers joins but is not quoted here, only the CREATE TABLE construction is.
- A comparison of pandas' DataFrame as a relational table is a claim this report makes by inference — the exact DataFrame-vs-table comparison is in a later leaf.

## Next targets

- Item 178: "Joins as stitching data" (the SQL join mechanics)
- Item 179: "Aggregates and grouping" (SQL GROUP BY, the aggregates) — whatever follows this node in the ledger
