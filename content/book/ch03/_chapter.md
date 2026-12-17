# Chapter 3: Data Fundamentals

This chapter is about the work before the model: look at the data, clean it, build features, pick features, split it honestly, wrap preprocessing in pipelines, and keep data and labels healthy in production.
After it, you can explore a new dataset, prepare it without leakage, and set up checks that catch bad data early.

```mermaid
flowchart LR
  S1["1. Data Exploration"] --> S2["2. Data Cleaning and<br/>Feature Engineering"]
  S2 --> S3["3. Feature Selection and<br/>Data Splitting"]
  S3 --> S4["4. Preprocessing Pipelines"]
  S4 --> S5["5. Data Quality and<br/>Preparation"]
  S5 --> S6["6. Nice to Know"]
  S1 -.- K1["Anscombe warning<br/>missing data types<br/>correlation traps"]
  S2 -.- K2["imputation, outliers<br/>scaling, encoding<br/>new features"]
  S3 -.- K3["filter, wrapper, embedded<br/>train, val, test<br/>stratified, time, group splits"]
  S4 -.- K4["Pipeline<br/>ColumnTransformer<br/>custom transformers"]
  S5 -.- K5["labels and agreement<br/>augmentation<br/>validation and drift"]
  S6 -.- K6["DVC, feature stores<br/>privacy laws<br/>data contracts"]
```
