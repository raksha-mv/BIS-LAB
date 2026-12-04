
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.impute import SimpleImputer


# ==========================================================
# 1. GENERATE GENE EXPRESSION DATASET
# ==========================================================

def generate_gene_data(n_samples=120, n_genes=50, random_state=42):

    rng = np.random.default_rng(random_state)

    half = n_samples // 2

    # Generate Control group expression
    control_expr = rng.normal(
        loc=6.0,
        scale=1.5,
        size=(half, n_genes)
    )

    # Generate Treated group expression
    treated_expr = rng.normal(
        loc=6.0,
        scale=1.5,
        size=(n_samples - half, n_genes)
    )

    # Add differential expression to first 8 genes
    treated_expr[:, :8] += rng.normal(
        loc=2.5,
        scale=0.6,
        size=(n_samples - half, 8)
    )

    # Combine both groups
    X = np.vstack([control_expr, treated_expr])

    y = np.array(
        ["Control"] * half +
        ["Treated"] * (n_samples - half)
    )

    # Generate gene names
    gene_names = [
        f"Gene_{i+1:02d}" for i in range(n_genes)
    ]

    df = pd.DataFrame(X, columns=gene_names)

    df["Group"] = y

    # Introduce 5% missing values
    mask = rng.random((n_samples, n_genes)) < 0.05

    df[gene_names] = df[gene_names].mask(mask)

    return df


# ==========================================================
# 2. DATA ANALYSIS PIPELINE
# ==========================================================

def run_pipeline(df, top_k_genes=10):

    gene_cols = [
        col for col in df.columns
        if col != "Group"
    ]

    print("\n======================================")
    print("       GENE EXPRESSION ANALYSIS")
    print("======================================")

    # ------------------------------------------------------
    # 3. DATASET OVERVIEW
    # ------------------------------------------------------

    print("\n1. DATASET OVERVIEW")

    print("Dataset shape:", df.shape)
    print("Number of samples:", len(df))
    print("Number of genes:", len(gene_cols))

    print("\nClass distribution:")
    print(df["Group"].value_counts())

    print("\nTotal missing values:")
    print(df[gene_cols].isna().sum().sum())

    # ------------------------------------------------------
    # 4. DATA CLEANING
    # ------------------------------------------------------

    print("\n2. DATA CLEANING")

    max_missing = int(0.3 * len(df))

    valid_genes = [
        gene for gene in gene_cols
        if df[gene].isna().sum() <= max_missing
    ]

    print("Genes before cleaning:", len(gene_cols))
    print("Genes after cleaning:", len(valid_genes))

    X = df[valid_genes].copy()
    y = df["Group"].copy()

    # Split dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    # Handle missing values using median imputation
    imputer = SimpleImputer(strategy="median")

    X_train = pd.DataFrame(
        imputer.fit_transform(X_train),
        columns=valid_genes,
        index=X_train.index
    )

    X_test = pd.DataFrame(
        imputer.transform(X_test),
        columns=valid_genes,
        index=X_test.index
    )

    print("Missing values handled successfully.")

    # ------------------------------------------------------
    # 5. DATA NORMALIZATION
    # ------------------------------------------------------

    print("\n3. DATA NORMALIZATION")

    scaler = StandardScaler()

    X_train_norm = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=valid_genes,
        index=X_train.index
    )

    X_test_norm = pd.DataFrame(
        scaler.transform(X_test),
        columns=valid_genes,
        index=X_test.index
    )

    print("Z-score normalization completed.")

    # ------------------------------------------------------
    # 6. DESCRIPTIVE STATISTICS
    # ------------------------------------------------------

    print("\n4. DESCRIPTIVE STATISTICS")

    print("\nOverall statistics:")

    print(
        X.describe().T[
            ["mean", "std", "min", "max"]
        ].head(5)
    )

    print("\nGroup-wise mean expression:")

    print(
        df.groupby("Group")[valid_genes[:5]].mean()
    )

    # ------------------------------------------------------
    # 7. FEATURE SELECTION
    # ------------------------------------------------------

    print("\n5. FEATURE SELECTION")

    k = min(top_k_genes, len(valid_genes))

    selector = SelectKBest(
        score_func=f_classif,
        k=k
    )

    X_train_selected = selector.fit_transform(
        X_train_norm,
        y_train
    )

    X_test_selected = selector.transform(
        X_test_norm
    )

    selected_genes = [
        valid_genes[i]
        for i in selector.get_support(indices=True)
    ]

    print("\nTop selected genes:")

    for gene in selected_genes:
        print(gene)

    # ------------------------------------------------------
    # 8. RANDOM FOREST CLASSIFICATION
    # ------------------------------------------------------

    print("\n6. RANDOM FOREST CLASSIFICATION")

    clf = RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )

    clf.fit(
        X_train_selected,
        y_train
    )

    y_pred = clf.predict(X_test_selected)

    accuracy = accuracy_score(y_test, y_pred)

    print("\nModel Accuracy:")
    print(f"{accuracy * 100:.2f}%")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred
        )
    )

    # ------------------------------------------------------
    # 9. PREPARE DATA FOR VISUALIZATION
    # ------------------------------------------------------

    print("\n7. GENERATING VISUALIZATIONS")

    X_all = pd.DataFrame(
        imputer.transform(X),
        columns=valid_genes,
        index=X.index
    )

    X_all_norm = pd.DataFrame(
        scaler.transform(X_all),
        columns=valid_genes,
        index=X.index
    )

    # ------------------------------------------------------
    # 10. CREATE THREE GRAPHS
    # ------------------------------------------------------

    fig, axes = plt.subplots(
        1, 3,
        figsize=(20, 7)
    )

    # GRAPH 1: HISTOGRAM

    top_gene = selected_genes[0]

    plot_data = X_all_norm.copy()
    plot_data["Group"] = y.values

    sns.histplot(
        data=plot_data,
        x=top_gene,
        hue="Group",
        bins=20,
        kde=True,
        ax=axes[0]
    )

    axes[0].set_title(
        "Gene Expression Histogram",
        fontsize=12
    )

    axes[0].set_xlabel("Normalized Expression")

    # GRAPH 2: BOX PLOT

    top_four = selected_genes[:4]

    melted = X_all_norm[top_four].copy()

    melted["Group"] = y.values

    melted_long = melted.melt(
        id_vars="Group",
        var_name="Gene",
        value_name="Expression"
    )

    sns.boxplot(
        data=melted_long,
        x="Gene",
        y="Expression",
        hue="Group",
        ax=axes[1]
    )

    axes[1].set_title(
        "Group-wise Box Plot",
        fontsize=12
    )

    axes[1].tick_params(
        axis="x",
        rotation=25
    )

    # GRAPH 3: HEATMAP

    order = y.sort_values().index

    heatmap_data = X_all_norm.loc[
        order,
        selected_genes
    ].T

    sns.heatmap(
        heatmap_data,
        cmap="coolwarm",
        center=0,
        ax=axes[2],
        cbar_kws={
            "label": "Z-score"
        }
    )

    axes[2].set_title(
        "Gene Expression Heatmap",
        fontsize=12
    )

    axes[2].set_xlabel("Samples")
    axes[2].set_ylabel("Genes")

    # ------------------------------------------------------
    # 11. SAVE AND DISPLAY GRAPHS
    # ------------------------------------------------------

    plt.tight_layout()

    save_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "gene_expression_analysis.png"
    )

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    print("\nGraph saved successfully!")
    print("File location:", save_path)

    plt.show(block=True)

    print("\n======================================")
    print("    ANALYSIS COMPLETED SUCCESSFULLY")
    print("======================================")


# ==========================================================
# 12. MAIN PROGRAM
# ==========================================================

if __name__ == "__main__":

    print("Starting Gene Expression Analysis...")

    dataset = generate_gene_data(
        n_samples=120,
        n_genes=50,
        random_state=42
    )

    run_pipeline(
        dataset,
        top_k_genes=10
    )
