# -*- coding: utf-8 -*-
"""
Created on Sat Apr 12 12:36:37 2025

@author: barth
"""

# Import packages
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import seaborn as sns
import matplotlib.pyplot as plt
import random
import string
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from itertools import groupby
from sklearn.linear_model import Lasso, QuantileRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
import shap
import os


# Load data
Neptun_code_Stud_id = pd.read_excel(r"Neptun_code_Stud_id.xlsx")
Neptun_results_orig = pd.read_excel(r"Neptun_results.xlsx")
Competence_results = pd.read_excel(r"Stud_Data_2021-22.xlsx")
Courses = pd.read_excel(r"Courses.xlsx")

Neptun_code_Stud_id.info()
Neptun_results_orig.info()
Competence_results.info()

# Data preparation
## Neptun results
# Szűrés: csak "Felvétel típusa = Kötelező"
Neptun_results = Neptun_results_orig[Neptun_results_orig['Felvétel típusa'] == 'Kötelező']
Neptun_results = Neptun_results[Neptun_results['Modulnév'] == 'gazdaságinformatikus']
Neptun_results['Tárgynév'] = Neptun_results['Tárgynév'].str.strip()

# "Bejegyzés dátuma" átalakítása datetime formátummá a pontos rendezéshez
Neptun_results['Bejegyzés dátuma'] = pd.to_datetime(Neptun_results['Bejegyzés dátuma'])

# Csoportosítás és a legkésőbbi dátum kiválasztása
columns_to_group_by = [
    'Modulkód', 'Modulnév', 'stud_id', 'Kód', 'Nem', 'Felvétel féléve', 'Tárgynév', 'Tárgykód'
]
Neptun_results = Neptun_results.loc[Neptun_results.groupby(columns_to_group_by)['Bejegyzés dátuma'].idxmax()]
 
# Segédtábla készítése egyedi Tárgynévvel és mesterséges kóddal
# def generate_code():
#     return ''.join(random.choices(string.ascii_uppercase + string.digits, k=6))

# Courses = Neptun_results[['Tárgynév']].drop_duplicates().reset_index(drop=True)
# Courses['TárgyID'] = Courses['Tárgynév'].apply(lambda _: generate_code())

# Egyedi stud_id számolása
unique_stud_ids = Neptun_results['stud_id'].nunique()
print(f"Egyedi stud_id száma: {unique_stud_ids}")

# Egyedi stud_id számolása minden TárgyID-hoz
Neptun_results = Neptun_results.merge(Courses, left_on='Tárgynév', right_on='Tárgynév')
stud_id_counts = Neptun_results.groupby('TárgyID')['stud_id'].nunique().reset_index()
stud_id_counts.rename(columns={'stud_id': 'Egyedi stud_id-k száma'}, inplace=True)

# Szűrés: legalább az összes egyedi stud_id 60%-ának megfelelő TárgyID-k
threshold = unique_stud_ids * 0.6
filtered_subjects = stud_id_counts[stud_id_counts['Egyedi stud_id-k száma'] >= threshold]

# Szűrés: csak azok a sorok maradnak, ahol a TárgyID szerepel a filtered_subjects-ben
filtered_targyid_list = filtered_subjects['TárgyID'].tolist()
Neptun_results = Neptun_results[Neptun_results['TárgyID'].isin(filtered_targyid_list)]

# Az eredmény ellenőrzése
print(f"Szűrt sorok száma: {len(Neptun_results)}")
print(Neptun_results.head())


# Jegyek átalakítása
grade_map = {
    'Elégtelen': 1,
    'Elégséges': 2,
    'Közepes': 3,
    'Jó': 4,
    'Jeles': 5
}
Neptun_results['Grade_Numeric'] = Neptun_results['Bejegyzés értéke'].map(grade_map)


## Competence test
Competence_results.info()

# Handle missing values
Competence_results = Competence_results.dropna()  # Alternatively, use imputation if necessary


# Merge the datasets
merged_data = Neptun_results.merge(Competence_results, on='stud_id', how='inner')


# Handle missing values
print(merged_data['Grade_Numeric'].isna().sum())
merged_data = merged_data.dropna()

# Descriptive analysis
print("Number of students:", merged_data['stud_id'].nunique())
print("Number of courses:", merged_data['TárgyID'].nunique())
print("Total course-grade records:", len(merged_data))
print(merged_data['Grade_Numeric'].describe())
print("Grade value counts:")
print(merged_data['Grade_Numeric'].value_counts())


# Assuming your grades are in the 'Grade_Numeric' column
plt.figure(figsize=(8, 5))
sns.histplot(data=merged_data, x='Grade_Numeric', bins=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5], kde=False)

# Customize the plot
plt.title('Distribution of Final Grades')
plt.xlabel('Grade')
plt.ylabel('Number of Records')
plt.xticks([1, 2, 3, 4, 5])  # Set x-ticks to match the grade values
plt.grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.show()

competence_cols = ['coll', 'comm', 'crea', 'crit']  
ability_cols = ['abil_1', 'abil_2', 'abil_3', 'abil_4', 'abil_5',
                'abil_6', 'abil_7', 'abil_8', 'abil_9', 'abil_10']            

# Descriptive stats for competences and abilities
print("Competence stats:")
print(merged_data[competence_cols].describe().T)

print("Ability stats:")
print(merged_data[ability_cols].describe().T)


corr = merged_data[competence_cols + ability_cols].corr(method='spearman')
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, cmap='coolwarm', center=0)
plt.title('Correlation Matrix for Competences and Abilities')
plt.show()


from factor_analyzer import calculate_kmo, calculate_bartlett_sphericity
kmo_all, kmo_model = calculate_kmo(merged_data[competence_cols + ability_cols])
chi_square_value, p_value = calculate_bartlett_sphericity(merged_data[competence_cols + ability_cols])
print("KMO:", kmo_model)
print("Bartlett's test p-value:", p_value)


# Correlation Analysis

# List of competence columns
competence_columns = [
    'abil_1', 'abil_2', 'abil_3', 'abil_4', 'abil_5',
    'abil_6', 'abil_7', 'abil_8', 'abil_9', 'abil_10',
    'coll', 'comm', 'crea', 'crit'
]

# Store results
results = []

# Loop through each course
for subject in merged_data['TárgyID'].unique():
    subject_data = merged_data[merged_data['TárgyID'] == subject]

    if len(subject_data) >= 10:  # Minimum data check
        corr = subject_data[['Grade_Numeric'] + competence_columns].corr(method='spearman')
        competence_corr = corr.loc[competence_columns, 'Grade_Numeric']
        results.append(pd.DataFrame({'TárgyID': subject, 'Competence': competence_corr.index, 'Correlation': competence_corr.values}))

# Combine all into one DataFrame
correlation_df = pd.concat(results)

# Pivot for heatmap
heatmap_data = correlation_df.pivot(index='TárgyID', columns='Competence', values='Correlation')

# Plot heatmap
plt.figure(figsize=(14, max(6, len(heatmap_data) * 0.5)))  # dynamic height
sns.heatmap(heatmap_data, annot=True, cmap='coolwarm', center=0, linewidths=0.5)
plt.title('Correlation between Grades and Competences per Course')
plt.xlabel('Competence')
plt.ylabel('Course (TárgyID)')
plt.tight_layout()
plt.show()

# Plot strong correlations heatmap
threshold = 0.2
strong_corr = heatmap_data.copy()
strong_corr[(strong_corr.abs() < threshold)] = None  # Hide weaker correlations

plt.figure(figsize=(14, max(6, len(strong_corr) * 0.5)))
sns.heatmap(strong_corr, annot=True, cmap='coolwarm', center=0, linewidths=0.5, vmin=-1, vmax=1)
plt.title(f'Strong Correlations (|r| ≥ {threshold}) between Grades and Competences')
plt.xlabel('Competence')
plt.ylabel('Course (TárgyID)')
plt.tight_layout()
plt.show()

# Plot weak correlations heatmap
threshold = 0.005
weak_corr = heatmap_data.copy()
weak_corr[(weak_corr.abs() > threshold)] = None  # Hide weaker correlations

plt.figure(figsize=(14, max(6, len(weak_corr) * 0.5)))
sns.heatmap(weak_corr, annot=True, cmap='coolwarm', center=0, linewidths=0.5, vmin=-1, vmax=1)
plt.title(f'Weak Correlations (|r| <= {threshold}) between Grades and Competences')
plt.xlabel('Competence')
plt.ylabel('Course (TárgyID)')
plt.tight_layout()
plt.show()
        



# Dimensional reduction
# Step 1: Define competence columns
competence_cols = [
    'abil_1', 'abil_2', 'abil_3', 'abil_4', 'abil_5',
    'abil_6', 'abil_7', 'abil_8', 'abil_9', 'abil_10',
    'coll', 'comm', 'crea', 'crit'
]

# Step 2: Rank-transform the ordinal variables (for Spearman-style PCA)
competence_data = merged_data[competence_cols].rank(method='average')

# Standardize
X_scaled = StandardScaler().fit_transform(competence_data)

# Run PCA without limiting components
pca_full = PCA()
pca_full.fit(X_scaled)

# Explained variance per component
explained_var = pca_full.explained_variance_ratio_
cumulative_var = np.cumsum(explained_var)

# Plot the elbow curve - 90%
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(cumulative_var) + 1), cumulative_var, marker='o')
plt.title('PCA Elbow Method: Cumulative Explained Variance')
plt.xlabel('Number of Principal Components')
plt.ylabel('Cumulative Explained Variance')
plt.grid(True)
plt.axhline(y=0.9, color='r', linestyle='--', label='90% variance')
plt.legend()
plt.tight_layout()
plt.show()

# Plot the elbow curve - 70%
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(cumulative_var) + 1), cumulative_var, marker='o')
plt.title('PCA Elbow Method: Cumulative Explained Variance')
plt.xlabel('Number of Principal Components')
plt.ylabel('Cumulative Explained Variance')
plt.grid(True)
plt.axhline(y=0.7, color='r', linestyle='--', label='70% variance')
plt.axhline(y=0.9, color='y', linestyle='--', label='90% variance')
plt.legend()
plt.tight_layout()
plt.show()


# Function to run PCA + regression modeling
def run_pca_model_analysis(n_components, label):
    # PCA
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)
    pca_df = pd.DataFrame(X_pca, columns=[f'{label}_PC{i+1}' for i in range(n_components)])
    
    # Combine with original data
    data_pca = pd.concat([merged_data.reset_index(drop=True), pca_df], axis=1)
    
    # Regression model per course
    results = []
    for course in data_pca['TárgyID'].unique():
        course_data = data_pca[data_pca['TárgyID'] == course]
        if len(course_data) >= 10:
            X = course_data[pca_df.columns]
            y = course_data['Grade_Numeric']
            
            model = LinearRegression()
            model.fit(X, y)
            y_pred = model.predict(X)
            r2 = r2_score(y, y_pred)
            
            results.append({
                'TárgyID': course,
                'R2': r2,
                'Model': label
            })
    return pd.DataFrame(results)

# Step 2: Run analysis for 5 and 10 components
results_6d = run_pca_model_analysis(6, '6D')
results_10d = run_pca_model_analysis(10, '10D')

# Combine results
comparison_df = pd.concat([results_6d, results_10d])

# Step 3: Pivot for side-by-side comparison
pivot_df = comparison_df.pivot(index='TárgyID', columns='Model', values='R2').dropna()

# --- Analysis & Visualization ---

# Bar plot comparison
pivot_df_sorted = pivot_df.sort_values(by='10D', ascending=False)

pivot_df_sorted.plot(kind='bar', figsize=(14, 6))
plt.title('Model Performance Comparison: 6D vs 10D PCA Dimensions')
plt.ylabel('R² Score')
plt.xlabel('Course (TárgyID)')
plt.xticks(rotation=90)
plt.legend(title='PCA Model')
plt.tight_layout()
plt.show()

# Scatter plot with line of equality
plt.figure(figsize=(6, 6))
sns.scatterplot(data=pivot_df, x='6D', y='10D')
plt.plot([0, 0.3], [0, 0.3], linestyle='--', color='red', label='Same R²')
plt.title('6D vs 10D Model Performance (R²)')
plt.xlabel('6D PCA R²')
plt.ylabel('10D PCA R²')
plt.legend()
plt.tight_layout()
plt.show()

# Summary Stats
mean_6d = pivot_df['6D'].mean()
mean_10d = pivot_df['10D'].mean()
print(f"Average R² (6D): {mean_6d:.3f}")
print(f"Average R² (10D): {mean_10d:.3f}")
print(f"Number of courses where 10D > 6D: {(pivot_df['10D'] > pivot_df['6D']).sum()} out of {len(pivot_df)}")


# Finalise & Label the PCA Dimensions

pc_labels = {
    'PC1': 'Applied Technical Implementation',
    'PC2': 'Development Tools & Process Structuring',
    'PC3': 'Strategic Inquiry and Research',
    'PC4': 'Creative and Collaborative Thinking',
    'PC5': 'Communication & User Interaction',
    'PC6': 'IT Change Leadership'
}



# Step 1: Re-run PCA with 6 dimensions (if not already done)
pca_final = PCA(n_components=6)
X_pca_final = pca_final.fit_transform(X_scaled)
pca_df_final = pd.DataFrame(X_pca_final, columns=[f'PC{i+1}' for i in range(6)])
data_pca = pd.concat([merged_data.reset_index(drop=True), pca_df_final], axis=1)

# Step 2: Fit regression model per course and extract coefficients
regression_profiles = []
for course in data_pca['TárgyID'].unique():
    course_data = data_pca[data_pca['TárgyID'] == course].dropna(subset=['Grade_Numeric'])

    if len(course_data) >= 10:
        X = course_data[[f'PC{i+1}' for i in range(6)]]
        y = course_data['Grade_Numeric']
        model = LinearRegression()
        model.fit(X, y)
        coefs = model.coef_

        profile = {'TárgyID': course}
        profile.update({f'PC{i+1}_coef': coefs[i] for i in range(6)})
        regression_profiles.append(profile)

coef_df = pd.DataFrame(regression_profiles).set_index('TárgyID')

# Step 3: Scale the coefficient profiles
scaler = StandardScaler()
coef_scaled = scaler.fit_transform(coef_df)

# Number of clusters - 4
inertias = []
K_range = range(1, 10)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42)
    km.fit(coef_scaled)
    inertias.append(km.inertia_)

plt.plot(K_range, inertias, marker='o')
plt.title('Elbow Method for Optimal k')
plt.xlabel('Number of clusters')
plt.ylabel('Inertia')
plt.grid(True)
plt.show()


# Step 4: K-Means clustering
kmeans = KMeans(n_clusters=4, random_state=42)
coef_df['KMeans_Cluster'] = kmeans.fit_predict(coef_scaled)

# Step 5: Hierarchical clustering
linkage_matrix = linkage(coef_scaled, method='ward')
coef_df['Hierarchical_Cluster'] = fcluster(linkage_matrix, t=4, criterion='maxclust')

# Optional: Display clusters
print(coef_df[['KMeans_Cluster', 'Hierarchical_Cluster']].sort_values('Hierarchical_Cluster'))

# Step 6: Cluster Summary (What skills dominate in each cluster?)
cluster_summary = coef_df.groupby('Hierarchical_Cluster').mean().drop(columns='KMeans_Cluster')
print("\nCluster Summary (Average Coefficients per PCA Dimension):")
print(cluster_summary)

#   Cluster	Top PCA Coefficients
#Hierarchical_Cluster	PC1_coef	PC2_coef	PC3_coef	PC4_coef	PC5_coef	PC6_coef
#1	-0.0030783865381785293	0.023546363412167776	0.0336032079332235	-0.02057654644470388	0.048730341178655025	-0.06063956365911872
#2	0.05930358172118022	-0.0233107208858071	-0.06289009422973071	-0.04959859426683015	0.12589096817467627	0.027260725242484928
#3	0.06730235448445086	0.019979926466358818	0.10937122439667109	0.040047887955964305	-0.007350990232056911	0.05811161509540771
#4	0.02101380554789393	0.06423797844704006	0.009165861652392995	0.09943078535486646	0.05490791036631504	-0.00640819984802879


#Heatmap of course profiles sorted by cluster:
plt.figure(figsize=(14, 8))
sns.heatmap(
    coef_df.sort_values('Hierarchical_Cluster').drop(columns=['KMeans_Cluster', 'Hierarchical_Cluster']),
    cmap='coolwarm',
    annot=True,
    annot_kws={"size": 7},  # Smaller numbers inside the cells
    fmt=".2f",
    linewidths=0.5,
    center=0,
    cbar_kws={"shrink": 0.6}
)
plt.title('Course Competence Profiles by Cluster', fontsize=12)
plt.xlabel('PCA Components', fontsize=10)
plt.ylabel('Courses', fontsize=10)
plt.xticks(rotation=45, ha='right', fontsize=8)
plt.yticks(fontsize=8)
plt.tight_layout()
plt.show()

#Dendrogram of courses:

plt.figure(figsize=(10, 5))
dendrogram(linkage_matrix, labels=coef_df.index, leaf_rotation=90)
plt.title('Hierarchical Clustering Dendrogram (Courses)')
plt.xlabel('Course (TárgyID)')
plt.ylabel('Distance')
plt.tight_layout()
plt.show()

# Final mapping
cluster_labels = {
    1: 'Communication-Focused, Light on Innovation',
    2: 'Hands-On & Delivery-Oriented',
    3: 'Strategic & Technically Proficient Courses',
    4: 'Creative & Team-Based Development'
}

coef_df['Cluster_Label'] = coef_df['Hierarchical_Cluster'].map(cluster_labels)


# Add cluster label to course name (row index)
labeled_df = coef_df.copy()
labeled_df['Labelled_Course'] = labeled_df['Cluster_Label'] + " | " + labeled_df.index
labeled_df = labeled_df.set_index('Labelled_Course')

# Sort by cluster for grouped rows
labeled_df_sorted = labeled_df.sort_values('Cluster_Label')

# Extract numeric coefficients only for plotting
plot_data = labeled_df_sorted.drop(columns=['KMeans_Cluster', 'Hierarchical_Cluster', 'Cluster_Label'])

# Plot
plt.figure(figsize=(14, 10))
sns.heatmap(
    plot_data,
    cmap='coolwarm',
    annot=True,
    annot_kws={"size": 7},
    fmt=".2f",
    linewidths=0.5,
    center=0,
    cbar_kws={"shrink": 0.6}
)

plt.title('Course Competence Profiles by Cluster', fontsize=13)
plt.xlabel('PCA Dimensions (Latent Competences)', fontsize=10)
plt.ylabel('Courses (Grouped and Labeled by Cluster)', fontsize=10)
plt.xticks(rotation=45, ha='right', fontsize=8)
plt.yticks(fontsize=7)

# Add horizontal lines between cluster groups
cluster_boundaries = [len(list(g)) for k, g in groupby(labeled_df_sorted['Cluster_Label'])]
current_pos = 0
for size in cluster_boundaries[:-1]:
    current_pos += size
    plt.axhline(current_pos, color='black', linestyle='--', linewidth=1)

plt.tight_layout()
plt.show()


# Analysis Part II
# Standardize competence features
scaler = StandardScaler()
merged_data[competence_cols] = scaler.fit_transform(merged_data[competence_cols])

# Store results
results = []

# Loop through each course
for subject in merged_data['TárgyID'].unique():
    subject_data = merged_data[merged_data['TárgyID'] == subject]

    if len(subject_data) >= 10:
        X = subject_data[competence_cols]
        y = subject_data['Grade_Numeric']

        models = {
            'LAD': QuantileRegressor(quantile=0.5, alpha=0.0),
            'Lasso': Lasso(alpha=0.1),
            'DecisionTree': DecisionTreeRegressor(max_depth=4, random_state=42),
            'XGBoost': XGBRegressor(objective='reg:squarederror', max_depth=4, n_estimators=50, random_state=42)
        }

        for model_name, model in models.items():
            model.fit(X, y)
            y_pred = model.predict(X)
            r2 = r2_score(y, y_pred)

            if model_name in ['Lasso', 'LAD']:
                importance = model.coef_
            elif model_name == 'DecisionTree':
                importance = model.feature_importances_
            elif model_name == 'XGBoost':
                importance = model.feature_importances_

            for feat, imp in zip(competence_cols, importance):
                results.append({
                    'TárgyID': subject,
                    'Model': model_name,
                    'Competence': feat,
                    'Importance': imp,
                    'R2': r2
                })

# Convert to DataFrame
results_df = pd.DataFrame(results)

# Example: Show top 5 rows
print(results_df.head())

results_df.Model.unique()

# Optional: save to Excel/CSV
results_df.to_csv("model_results_by_subject.csv", index=False)

# Results
def plot_importance_heatmap(model_name):
    pivot = results_df[results_df['Model'] == model_name].pivot(index='TárgyID', columns='Competence', values='Importance')
    
    plt.figure(figsize=(14, max(6, len(pivot) * 0.4)))
    sns.heatmap(pivot, annot=True, cmap='coolwarm', center=0, linewidths=0.5)
    plt.title(f'{model_name} - Competence Importance Heatmap')
    plt.xlabel('Competence')
    plt.ylabel('Course (TárgyID)')
    plt.tight_layout()
    plt.show()

# Example - 'LAD', 'Lasso', 'DecisionTree', 'XGBoost'
plot_importance_heatmap('Lasso')
plot_importance_heatmap('LAD')
plot_importance_heatmap('DecisionTree')
plot_importance_heatmap('XGBoost')

#Top 3 Competences Per Course (per Model)
#Helps identify the dominant competences for each course.

top_competences = []

for model in results_df['Model'].unique():
    model_data = results_df[results_df['Model'] == model]
    for course in model_data['TárgyID'].unique():
        course_data = model_data[model_data['TárgyID'] == course]
        top3 = course_data.reindex(course_data['Importance'].abs().sort_values(ascending=False).index).head(3)
        for _, row in top3.iterrows():
            top_competences.append({
                'TárgyID': course,
                'Model': model,
                'Top Competence': row['Competence'],
                'Importance': row['Importance'],
                'R2': row['R2']
            })

top_df = pd.DataFrame(top_competences)
display(top_df.head(10))  # Show a sample

# Optional: save to Excel
top_df.to_excel("top_competences_per_course.xlsx", index=False)

# 1. Countplot: Frequency of each competence as Top 3 (grouped by model)
plt.figure(figsize=(16, 8))
sns.countplot(data=top_df, y='Top Competence', hue='Model', order=top_df['Top Competence'].value_counts().index)
plt.title('Top 3 Competences per Course by Model (Count Frequency)')
plt.xlabel('Count')
plt.ylabel('Competence')
plt.legend(title='Model')
plt.tight_layout()
plt.show()


# 2. Heatmap: Presence of competence in top 3 for each course and model
heatmap_data = top_df.copy()
heatmap_data['Presence'] = 1
pivot = heatmap_data.pivot_table(index='TárgyID', columns=['Model', 'Top Competence'], values='Presence', fill_value=0)

plt.figure(figsize=(18, max(6, len(pivot) * 0.5)))
sns.heatmap(pivot, cmap='Blues', cbar=False, linewidths=0.5, linecolor='gray')
plt.title('Top 3 Competences Presence per Course and Model')
plt.xlabel('Model & Competence')
plt.ylabel('Course (TárgyID)')
plt.tight_layout()
plt.show()

# 3. Average importance of each competence per model
avg_importance = top_df.groupby(['Model', 'Top Competence'])['Importance'].mean().reset_index()

plt.figure(figsize=(16, 8))
sns.barplot(data=avg_importance, x='Importance', y='Top Competence', hue='Model')
plt.title('Average Importance of Top 3 Competences by Model')
plt.xlabel('Average Coefficient / Feature Importance')
plt.ylabel('Competence')
plt.tight_layout()
plt.show()


# 4. Boxplot of R² scores per model
plt.figure(figsize=(10, 6))
sns.boxplot(data=top_df, x='Model', y='R2')
sns.swarmplot(data=top_df, x='Model', y='R2', color=".25", alpha=0.8)
plt.title('R² Score Distribution by Model')
plt.ylabel('R²')
plt.xlabel('Model')
plt.tight_layout()
plt.show()

#R² Score Comparison Across Models
#Compare model fit quality for each course.

r2_summary = results_df.groupby(['TárgyID', 'Model'])['R2'].mean().reset_index()
pivot_r2 = r2_summary.pivot(index='TárgyID', columns='Model', values='R2')

pivot_r2.plot(kind='bar', figsize=(14, 6))
plt.title('Model R² Comparison by Course')
plt.ylabel('R² Score')
plt.xlabel('Course (TárgyID)')
plt.xticks(rotation=90)
plt.tight_layout()
plt.legend(title='Model')
plt.show()


# Make a directory to save plots
os.makedirs("shap_plots", exist_ok=True)

# Loop through each course
for course_id in merged_data['TárgyID'].unique():
    course_data = merged_data[merged_data['TárgyID'] == course_id]
    if len(course_data) < 10:
        continue  # Skip small samples

    X = course_data[competence_cols]
    y = course_data['Grade_Numeric']

    model = XGBRegressor(objective='reg:squarederror', max_depth=4, n_estimators=50, random_state=42)
    model.fit(X, y)

    explainer = shap.Explainer(model, X)
    shap_values = explainer(X)

    # 1. Bar Plot: Average feature impact
    plt.figure()
    shap.summary_plot(shap_values, X, plot_type="bar", show=False)
    plt.title(f"{course_id} - SHAP Feature Impact")
    plt.tight_layout()
    plt.savefig(f"shap_plots/{course_id}_bar.png")
    plt.close()

    # 2. Beeswarm plot: Distribution across students
    plt.figure()
    shap.summary_plot(shap_values, X, show=False)
    plt.title(f"{course_id} - SHAP Beeswarm")
    plt.tight_layout()
    plt.savefig(f"shap_plots/{course_id}_swarm.png")
    plt.close()

print("SHAP plots saved in the 'shap_plots' folder.")