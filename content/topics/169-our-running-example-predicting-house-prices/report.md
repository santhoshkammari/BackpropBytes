# 169 — Our Running Example — Predicting House Prices

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The dataset that the entire plotting branch will work from for the rest of that chapter: the **Ames Housing dataset** (from Kaggle's competition "House Prices: Advanced Regression Techniques"), the original of which was provided by the **Ames City Assessor's Office** to Professor Dean De Cock in 2011. It contains **2,930 houses** that were sold in Ames, Iowa between 2006 and 2010, each with **about 80 predictor variables** describing the property (size, age, location, condition, construction, amenities) and the **continuous target variable SalePrice** (the dollar amount it sold for). It is the canonical teaching DataFrame because it is realistic: it has mixed numeric/categorical feature types, missing values scattered across columns, outliers (e.g. GrLivArea > 5000), redundant variables (GarageCars and GarageArea), and enough structure that both correlation bar charts and scatter plots of the top-2 features — OverallQual and GrLivArea — answer the fundamental questions: what kind of houses are in Ames, how do sales happen, and how do quality and size change their price. This leaf does not draw any charts itself; it names the data and its grammar so every chart in 170+ will be drawn on the same set of columns.

## Deep reads

### Source 1: Veridical Data Science — Chapter 8, Section 8.4 (Ames House Price Prediction Project)
**URL:** https://vdsbook.com/08-prediction_intro
- "For this project, we will use data that contains information on houses sold in Ames from 2006 to 2010 that has been provided by De Cock (2011). According to the paper that he wrote about this dataset, De Cock obtained this data directly from the Ames City Assessor's Office."
- "The response variable is the *sale price* of the houses, which is a continuous numeric variable. The dataset contains around 80 predictor variables (columns) measured for each of the 2,930 houses (rows) that were sold in Ames between 2006 and 2010."
- Ames is "a college town in the state of Iowa." The dataset: "2,930 houses (rows) that were sold in Ames between 2006 and 2010."
- The evaluation plan: "we will split the data into training, validation, and test sets" using a time-based split (training = earliest 60% of the data; validation = 20%; test = 20%).
- Cleaning steps: "we immediately excluded all 29 nonresidential properties from the data (based on the `MS Zoning` variable). We also excluded all 517 sales that were foreclosures, adjoining land purchases, deed reallocations, internal-family sales, and incomplete houses (based on the `Sale Condition` variable)."
- EDA: a bar chart "displaying the correlation of each numeric predictor variable with the response variable (sale price) ... the quality of the house (`overall_qual`) and the total living area (`gr_liv_area`) of the house are the two features that are most highly correlated with the sale price."
- "It is helpful to see that these relationships look quite strong... When training some predictive algorithms in the upcoming chapters, we will expect these features to be strong predictors of sale price."

### Source 2: MachineLearningMastery — Feature Relationships 101: Lessons from the Ames Housing Data
**URL:** https://machinelearningmastery.com/feature-relationships-101/
- "In this exploration, we'll dive deep into the Ames Housing dataset, shedding light on the relationships between various features and their correlation with the sale price. Harnessing the power of data visualization, we'll unveil patterns, trends, and insights."
- The top 10 features most correlated with SalePrice (printed from `Ames.corr(numeric_only=True)['SalePrice'].sort_values(ascending=False)[1:11]`):
  1. OverallQual 0.790661 — "rated on a scale from 1 (Very Poor) to 10 (Very Excellent)"
  2. GrLivArea 0.719980 — "Above Ground Living Area, measured in square feet"
  3. TotalBsmtSF 0.652268 — "Total Basement Area, represented in square feet"
  4. 1stFlrSF 0.642623 — "First Floor Square Feet"
  5. GarageCars 0.639017 — "Size of Garage in terms of car capacity"
  6. GarageArea 0.635029 — "Size of Garage, measured in square feet"
  7. YearBuilt 0.544569
  8. FullBath 0.535175
  9. GarageYrBlt 0.521105
  10. YearRemodAdd 0.514720
- A heatmap of the correlations of the top features, with a note that "There is no blue in the heatmap above because only the 10 most positively correlated columns are concerned."
- Four scatter plots — SalePrice vs OverallQual, GrLivArea, TotalBsmtSF, and 1stFlrSF. Conclusion: "At 2500 sq. ft. and above, the dots are dispersed, suggesting that there is a wide range in the house price in which the area is not strongly correlated or not effectively explained."
- "Features most correlated are the features with best predictive power... Correlated features may also caused by some other common factor."

### Source 3: CMU Capstone — Exploring the Housing Market in Ames, Iowa
**URL:** https://www.stat.cmu.edu/capstoneresearch/fall2024/315files_f24/team23.html
- "In this Ames house data, we will analyze a random sample of 2930 houses and 82 variables. The data is organized by City Parcel Identification Number by row and each column is the variable value associated with each observation."
- "Since we are interested in houses in Ames, Iowa, we will examine the type of houses in Ames, how the houses have been/are being purchased, and how have the features of houses changed the price over time."
- Research questions: (1) "what kind of houses are in Ames, how do they vary by neighborhood, and how have amenities of houses changed over time"; (2) "how does the nature of a housing sale impact its sale price"; (3) "how do the quality and condition of a house impact the price of a house? Also, how does the average sale price change over time in accordance with economic shifts?"
- The head output confirms real values: SalePrice 215000, 105000, 172000, 244000, 189900, 195500; YearBuilt 1960, 1961, 1958, 1968, 1997, 1998; Overall.Qual 6, 5, 6, 7, 5, 6.
- House style frequency table: 1Story 1481, 2Story 873, 1.5Fin 314, 2.5Unf 24, SFoyer 83, 1.5Unf 19, 2.5Fin 8, SLvl 128.

## The single fact

**The running example is one dataset: 2,930 houses sold in Ames, Iowa between 2006 and 2010, described by about 80 predictor variables, whose target is the continuous sale price; the data is taught by De Cock (2011) from the Ames City Assessor's Office; its first two correlations are OverallQual (0.79) and GrLivArea (0.72) with SalePrice, so every chart we draw in this chapter is drawn from a single table of properties whose price depends on quality, size, and the rest of the 78 columns that its honestly messy real-world structure provides.**

## What is still missing

- The Kaggle competition page's exact feature list and column types (Train.csv 1460 rows, Test.csv 1459 rows, 80 features each); I did not fetch the Kaggle UI page (blocked) — the dataset structure is confirmed by the Ames Data Dictionary (raw .txt) instead.
- The missing-value table by column (LotFrontage, Alley, PoolQC etc. carry the most NAs) — mentioned by all sources as "missing values" but not enumerated in my three sources.
- The graphing vocabulary of the column names vs the matplotlib/Sklearn/Seaborn column-rename conventions (lowercase underscore) — appears in vdsbook (Section 8.4.4) but I rely on my other sources for the rename.
- The training/validation/test split in detail was covered by vdsbook but not fully demonstrated in follow-up.

## Next targets

- Item 170: "Choosing the Right Chart" (bar vs scatter vs histogram versus box, matching the chart to the question)
- Item 171: "Seaborn — Statistical Visualization Without the Suffering" (seaborn on top of matplotlib for the Ames pairs/plots)
- Item 172: "The Color Problem Nobody Talks About" (why color choices matter on heatmaps and scatter plots of this dataset)
