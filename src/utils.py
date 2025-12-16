import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve
import warnings
warnings.filterwarnings('ignore')

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def plot_confusion_matrix(y_true, y_pred, labels=None, title='Confusion Matrix'):
    """绘制混淆矩阵"""
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.show()


def plot_roc_curve(y_true, y_pred_proba):
    """绘制ROC曲线"""
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    auc = np.trapz(tpr, fpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.3f})', linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.show()


def plot_precision_recall_curve(y_true, y_pred_proba):
    """绘制Precision-Recall曲线"""
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
    pr_auc = np.trapz(precision, recall)

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, label=f'PR Curve (AUC = {pr_auc:.3f})', linewidth=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    plt.show()


def plot_feature_importance(importance_df, top_n=20, title='Feature Importance'):
    """绘制特征重要性"""
    if importance_df is None or importance_df.empty:
        print("没有特征重要性数据")
        return

    plt.figure(figsize=(10, 8))
    top_features = importance_df.head(top_n)

    sns.barplot(data=top_features, x='importance', y='feature')
    plt.title(title)
    plt.xlabel('Importance')
    plt.ylabel('Features')
    plt.tight_layout()
    plt.show()


def plot_distribution(df, column, target=None, bins=30):
    """绘制分布图"""
    plt.figure(figsize=(10, 6))

    if target is not None:
        for label in df[target].unique():
            subset = df[df[target] == label]
            plt.hist(subset[column], bins=bins, alpha=0.6,
                    label=f'{target} = {label}', density=True)
        plt.legend()
    else:
        plt.hist(df[column], bins=bins, alpha=0.7, density=True)

    plt.title(f'Distribution of {column}')
    plt.xlabel(column)
    plt.ylabel('Density')
    plt.grid(True, alpha=0.3)
    plt.show()


def plot_correlation_matrix(df, figsize=(12, 10)):
    """绘制相关性矩阵"""
    # 只选择数值列
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    corr_matrix = df[numeric_cols].corr()

    plt.figure(figsize=figsize)
    sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', center=0,
                square=True, cbar_kws={"shrink": .8})
    plt.title('Correlation Matrix')
    plt.tight_layout()
    plt.show()


def print_data_summary(df, name="Dataset"):
    """打印数据集摘要"""
    print(f"\n=== {name} Summary ===")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nData Types:")
    print(df.dtypes.value_counts())
    print(f"\nMissing Values:")
    missing = df.isnull().sum()
    print(missing[missing > 0] if missing.any() else "No missing values")
    print(f"\nNumeric Features Summary:")
    print(df.describe())


def detect_outliers(df, column, method='iqr'):
    """检测异常值"""
    if method == 'iqr':
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
        return outliers, lower_bound, upper_bound

    elif method == 'zscore':
        z_scores = np.abs((df[column] - df[column].mean()) / df[column].std())
        outliers = df[z_scores > 3]
        return outliers, -3, 3

    else:
        raise ValueError("Method must be 'iqr' or 'zscore'")


def optimize_threshold(y_true, y_pred_proba, metric='f1'):
    """优化分类阈值"""
    from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score

    thresholds = np.arange(0, 1, 0.01)
    scores = []

    for threshold in thresholds:
        y_pred = (y_pred_proba >= threshold).astype(int)

        if metric == 'f1':
            score = f1_score(y_true, y_pred)
        elif metric == 'precision':
            score = precision_score(y_true, y_pred)
        elif metric == 'recall':
            score = recall_score(y_true, y_pred)
        elif metric == 'accuracy':
            score = accuracy_score(y_true, y_pred)
        else:
            raise ValueError("Metric must be 'f1', 'precision', 'recall', or 'accuracy'")

        scores.append(score)

    best_threshold = thresholds[np.argmax(scores)]
    best_score = max(scores)

    plt.figure(figsize=(8, 5))
    plt.plot(thresholds, scores, linewidth=2)
    plt.axvline(best_threshold, color='red', linestyle='--',
               label=f'Best Threshold = {best_threshold:.2f}')
    plt.xlabel('Threshold')
    plt.ylabel(metric.capitalize())
    plt.title(f'{metric.capitalize()} Score vs Threshold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

    return best_threshold, best_score


def save_submission(predictions, test_ids, filename='submission.csv'):
    """保存提交文件"""
    submission = pd.DataFrame({
        'id': test_ids,
        'diagnosed_diabetes': predictions
    })
    submission.to_csv(filename, index=False)
    print(f"提交文件已保存: {filename}")
    return submission


def cross_validate_scores(model, X, y, cv=5, scoring='roc_auc'):
    """获取交叉验证的详细分数"""
    from sklearn.model_selection import cross_validate

    cv_results = cross_validate(
        model, X, y, cv=cv,
        scoring=['roc_auc', 'accuracy', 'precision', 'recall', 'f1'],
        return_train_score=False
    )

    print("交叉验证结果:")
    for metric in cv_results.keys():
        if metric.startswith('test_'):
            metric_name = metric.replace('test_', '').upper()
            scores = cv_results[metric]
            print(f"{metric_name:>10}: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")

    return cv_results


def plot_learning_curve(model, X, y, cv=5):
    """绘制学习曲线"""
    from sklearn.model_selection import learning_curve

    train_sizes, train_scores, val_scores = learning_curve(
        model, X, y, cv=cv, train_sizes=np.linspace(0.1, 1.0, 10),
        scoring='roc_auc', n_jobs=-1
    )

    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)

    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Training Score')
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                     alpha=0.1, color='blue')

    plt.plot(train_sizes, val_mean, 'o-', color='red', label='Validation Score')
    plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std,
                     alpha=0.1, color='red')

    plt.xlabel('Training Set Size')
    plt.ylabel('ROC AUC Score')
    plt.title('Learning Curve')
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.show()