import pandas as pd
import matplotlib.pyplot as plt

# Load and clean the data (with Latin-1 encoding to avoid decode issues)
df1 = pd.read_csv("ncvoter9.csv", dtype=str, encoding="latin1")
df2 = pd.read_csv("ncvoter13.csv", dtype=str, encoding="latin1")

# Remove empty columns
mask1 = pd.Series(df1.columns).str.strip() != ""
mask2 = pd.Series(df2.columns).str.strip() != ""
df1 = df1.loc[:, mask1.values]
df2 = df2.loc[:, mask2.values]

# Get county names
county1 = df1["county_desc"].iloc[0]
county2 = df2["county_desc"].iloc[0]

# Convert numeric and date columns
df1["age_at_year_end"] = pd.to_numeric(df1["age_at_year_end"], errors="coerce")
df2["age_at_year_end"] = pd.to_numeric(df2["age_at_year_end"], errors="coerce")
df1["registr_dt"] = pd.to_datetime(df1["registr_dt"], errors="coerce")
df2["registr_dt"] = pd.to_datetime(df2["registr_dt"], errors="coerce")

# Setup subplots
plt.figure(figsize=(16, 36))

# 1. Party Affiliation
plt.subplot(6, 2, 1)
p1 = df1["party_cd"].value_counts().sort_index()
p2 = df2["party_cd"].value_counts().sort_index()
parties = sorted(set(p1.index).union(p2.index))
p1 = p1.reindex(parties, fill_value=0)
p2 = p2.reindex(parties, fill_value=0)
x = range(len(parties))
plt.bar([i - 0.2 for i in x], p1, width=0.4, label=county1)
plt.bar([i + 0.2 for i in x], p2, width=0.4, label=county2)
plt.xticks(x, parties)
plt.title("Party Affiliation")
plt.legend()

# 2. Age Distribution
plt.subplot(6, 2, 2)
df1["age_at_year_end"].plot(kind='hist', bins=20, alpha=0.5, label=county1)
df2["age_at_year_end"].plot(kind='hist', bins=20, alpha=0.5, label=county2)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.legend()

# 3. Gender Breakdown
plt.subplot(6, 2, 3)
g1 = df1["gender_code"].value_counts()
g2 = df2["gender_code"].value_counts()
genders = sorted(set(g1.index).union(g2.index))
g1 = g1.reindex(genders, fill_value=0)
g2 = g2.reindex(genders, fill_value=0)
x = range(len(genders))
plt.bar([i - 0.2 for i in x], g1, width=0.4, label=county1)
plt.bar([i + 0.2 for i in x], g2, width=0.4, label=county2)
plt.xticks(x, genders)
plt.title("Gender Breakdown")
plt.legend()

# 4. Ethnicity Breakdown
plt.subplot(6, 2, 4)
e1 = df1["ethnic_code"].value_counts()
e2 = df2["ethnic_code"].value_counts()
eths = sorted(set(e1.index).union(e2.index))
e1 = e1.reindex(eths, fill_value=0)
e2 = e2.reindex(eths, fill_value=0)
x = range(len(eths))
plt.bar([i - 0.2 for i in x], e1, width=0.4, label=county1)
plt.bar([i + 0.2 for i in x], e2, width=0.4, label=county2)
plt.xticks(x, eths)
plt.title("Ethnicity Breakdown")
plt.legend()

# 5. Race Breakdown
plt.subplot(6, 2, 5)
r1 = df1["race_code"].value_counts()
r2 = df2["race_code"].value_counts()
races = sorted(set(r1.index).union(r2.index))
r1 = r1.reindex(races, fill_value=0)
r2 = r2.reindex(races, fill_value=0)
x = range(len(races))
plt.bar([i - 0.2 for i in x], r1, width=0.4, label=county1)
plt.bar([i + 0.2 for i in x], r2, width=0.4, label=county2)
plt.xticks(x, races)
plt.title("Race Breakdown")
plt.legend()

# 6. Registration Over Time
plt.subplot(6, 2, 6)
df1["registr_year"] = df1["registr_dt"].dt.year
df2["registr_year"] = df2["registr_dt"].dt.year
df1["registr_year"].value_counts().sort_index().plot(label=county1)
df2["registr_year"].value_counts().sort_index().plot(label=county2)
plt.title("Registration Over Time")
plt.xlabel("Year")
plt.ylabel("Count")
plt.legend()

# 7. Voter Status
plt.subplot(6, 2, 7)
v1 = df1["voter_status_desc"].value_counts()
v2 = df2["voter_status_desc"].value_counts()
vstat = sorted(set(v1.index).union(v2.index))
v1 = v1.reindex(vstat, fill_value=0)
v2 = v2.reindex(vstat, fill_value=0)
x = range(len(vstat))
plt.bar([i - 0.2 for i in x], v1, width=0.4, label=county1)
plt.bar([i + 0.2 for i in x], v2, width=0.4, label=county2)
plt.xticks(x, vstat, rotation=45)
plt.title("Voter Status")
plt.legend()

# 8. Age Group by Party
plt.subplot(6, 2, 8)
bins = [18, 30, 45, 60, 75, 100]
labels = ["18-29", "30-44", "45-59", "60-74", "75+"]
df1["age_group"] = pd.cut(df1["age_at_year_end"], bins=bins, labels=labels, right=False)
df2["age_group"] = pd.cut(df2["age_at_year_end"], bins=bins, labels=labels, right=False)
grp1 = df1.groupby("age_group", observed=True)["party_cd"].value_counts().unstack().fillna(0)
grp2 = df2.groupby("age_group", observed=True)["party_cd"].value_counts().unstack().fillna(0)
grp1.plot(kind="bar", stacked=True, ax=plt.gca(), title="Age Group by Party - " + county1, legend=False)

# 9. Precinct Sizes
plt.subplot(6, 2, 9)
prec1 = df1["precinct_desc"].value_counts().nlargest(10)
prec2 = df2["precinct_desc"].value_counts().nlargest(10)
prec1.plot(kind="barh", label=county1, alpha=0.7)
plt.title("Top 10 Precinct Sizes - " + county1)

# 10. City-Level Voter Count
plt.subplot(6, 2, 10)
city1 = df1["res_city_desc"].value_counts().nlargest(10)
city2 = df2["res_city_desc"].value_counts().nlargest(10)
city1.plot(kind="bar", label=county1, alpha=0.6)
plt.title("Top 10 Cities by Voter Count - " + county1)

# 11. Birth State
plt.subplot(6, 2, 11)
b1 = df1["birth_state"].value_counts().nlargest(10)
b2 = df2["birth_state"].value_counts().nlargest(10)
b1.plot(kind="bar", label=county1, alpha=0.6)
plt.title("Top 10 Birth States - " + county1)

# 12. Driver's License vs Status (simplified bar)
plt.subplot(6, 2, 12)
d1 = df1["drivers_lic"].value_counts()
d2 = df2["drivers_lic"].value_counts()
dkeys = sorted(set(d1.index).union(d2.index))
d1 = d1.reindex(dkeys, fill_value=0)
d2 = d2.reindex(dkeys, fill_value=0)
x = range(len(dkeys))
plt.bar([i - 0.2 for i in x], d1, width=0.4, label=county1)
plt.bar([i + 0.2 for i in x], d2, width=0.4, label=county2)
plt.xticks(x, dkeys)
plt.title("Driver's License Field Presence")
plt.legend()

plt.tight_layout()
plt.show()