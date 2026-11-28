# load pandas and data
import pandas as pd 
df = pd.read_csv("data/student_dropout_risk_2026.csv")

#exploratory data analysis
print("Rows and columns:", df.shape)
print(df.head())

#count missing values in each column
print("Missing values per column:")
print(df.isnull().sum())

#count rows that are copies
print("Duplicate rows:", df.duplicated().sum())

# Drop person_id column
df = df.drop(columns=["person_id"])

# List the text columns
text_columns = ["gender", "nationality", "family_income_level", "course_type", "study_mode"]

# Show values in text columns
for column in text_columns:
    print(df[column].value_counts())

# Save cleaned data as new file
df.to_csv("data/clean_student_data.csv", index=False)
print("Clean data saved. Rows and columns:", df.shape)

#---- EDA ----

# Show all columns when printing
pd.set_option("display.max_columns", None)

# Summary stats for every number column (count, mean, min, max, etc.)
# .T flips the table so each column is a row - easier to read
# .round(2) keeps 2 decimal places
print(df.describe().T.round(2))

# What percent of students dropped out vs stayed?
print("Dropout rate:")
print(df["dropout"].value_counts(normalize=True).round(2))

# Compare the average of each number column for students who stayed (0) vs dropped out (1)
print("Averages by dropout:")
print(df.groupby("dropout").mean(numeric_only=True).T.round(2))


# -----Charts----

import matplotlib.pyplot as plt

# One color for every chart
blue = "#2a78d6"

# Chart 1: How many students stayed vs dropped out?
counts = df["dropout"].value_counts().sort_index()
plt.figure(figsize=(6, 4))
plt.bar(["Stayed", "Dropped out"], counts, color=blue)
plt.title("Students who stayed vs dropped out")
plt.ylabel("Number of students")
plt.savefig("charts/01_dropout_counts.png", bbox_inches="tight")
plt.close()

# Chart 2: Semester 1 GPA for students who stayed vs dropped out
stayed_gpa = df[df["dropout"] == 0]["gpa_semester_1"]
dropped_gpa = df[df["dropout"] == 1]["gpa_semester_1"]
plt.figure(figsize=(6, 4))
plt.boxplot([stayed_gpa, dropped_gpa])
plt.xticks([1, 2], ["Stayed", "Dropped out"])
plt.title("Semester 1 GPA: stayed vs dropped out")
plt.ylabel("GPA")
plt.savefig("charts/02_gpa_by_dropout.png", bbox_inches="tight")
plt.close()

# Chart 3: Dropout rate for each family income level
income_rate = df.groupby("family_income_level")["dropout"].mean() * 100
income_rate = income_rate[["Low", "Middle", "High"]]
plt.figure(figsize=(6, 4))
plt.bar(income_rate.index, income_rate, color=blue)
plt.title("Dropout rate by family income level")
plt.ylabel("Dropout rate (%)")
plt.savefig("charts/03_dropout_by_income.png", bbox_inches="tight")
plt.close()

# Chart 4: How do columns correlate?
correlations = df.corr(numeric_only=True)["dropout"].drop("dropout").sort_values()
plt.figure(figsize=(7, 8))
plt.barh(correlations.index, correlations, color=blue)
plt.axvline(0, color="gray", linewidth=1)
plt.title("Correlation of each factor with dropout")
plt.xlabel("Correlation (negative = less likely to drop out)")
plt.savefig("charts/04_correlation_with_dropout.png", bbox_inches="tight")
plt.close()

print("4 charts saved in the charts folder")

# -----Outlier Review----

# Columns to check for unusual values
outlier_columns = ["admission_grade", "age"]

# Chart number for each column, so the file names stay in order
chart_numbers = {"admission_grade": "07", "age": "08"}

for column in outlier_columns:
    # Find the middle 50% of values
    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)
    iqr = q3 - q1

    # The IQR rule: values beyond 1.5 x IQR from the middle 50% are outliers
    lower_limit = q1 - 1.5 * iqr
    upper_limit = q3 + 1.5 * iqr
    outliers = df[(df[column] < lower_limit) | (df[column] > upper_limit)]

    print(column, "- outlier limits:", round(lower_limit, 1), "to", round(upper_limit, 1))
    print(column, "- number of outliers:", len(outliers))
    if len(outliers) > 0:
        print(column, "- dropout rate of outliers:", round(outliers["dropout"].mean(), 3))

    # Box plot so we can see the outliers
    plt.figure(figsize=(6, 4))
    plt.boxplot(df[column])
    plt.xticks([1], [column])
    plt.title("Outlier check: " + column)
    plt.savefig("charts/" + chart_numbers[column] + "_outliers_" + column + ".png", bbox_inches="tight")
    plt.close()

# Students under 18 are not outliers by the IQR rule, but are worth checking
# because the data looks like college data
under_18 = df[df["age"] < 18]
print("Students under 18:", len(under_18))
print("Dropout rate under 18:", round(under_18["dropout"].mean(), 3))
print("Dropout rate overall:", round(df["dropout"].mean(), 3))

# ---- Save Summary Stats tables ----

# Summary statistics for every number column
summary_stats = df.describe().T.round(2)
summary_stats.to_csv("summary_statistics.csv")

# Averages for students who stayed (0) vs dropped out (1)
averages_by_dropout = df.groupby("dropout").mean(numeric_only=True).T.round(2)
averages_by_dropout.to_csv("averages_by_dropout.csv")

print("Summary tables saved: summary_statistics.csv and averages_by_dropout.csv")
