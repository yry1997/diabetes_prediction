import pandas as pd
import numpy as np
import argparse
import sys
import os
from datetime import datetime

# 添加src目录到路径，这样可以直接导入模块
# __file__是当前脚本的路径，os.path.dirname获取目录名
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.feature_engineering import FeatureEngineer
from src.model_training import ModelTrainer 
import warnings
warnings.filterwarnings('ignore')


def load_data(data_path='data'):
    """
    加载训练、测试和样例提交数据

    Args:
        data_path: 数据文件所在目录

    Returns:
        tuple: (train_df, test_df, sample_submission_df)
    """
    print("加载数据...")
    try:
        # 加载训练集，包含特征和标签
        train = pd.read_csv(f'{data_path}/train.csv')
        # 加载测试集，只包含特征
        test = pd.read_csv(f'{data_path}/test.csv')
        # 加载样例提交文件，了解提交格式
        sample_submission = pd.read_csv(f'{data_path}/sample_submission.csv')

        print(f"训练集大小: {train.shape}")
        print(f"测试集大小: {test.shape}")
        return train, test, sample_submission
    except FileNotFoundError as e:
        print(f"错误: 找不到数据文件 - {e}")
        print("请确保数据文件在data目录下")
        sys.exit(1)


def basic_eda(train_df):
    """
    执行基础的探索性数据分析

    这个函数提供快速的数据概览：
    1. 数据集形状
    2. 目标变量分布（检查是否平衡）
    3. 缺失值情况
    4. 数值特征的基本统计

    Args:
        train_df: 训练数据DataFrame
    """
    print("\n=== 基础数据信息 ===")
    print(f"训练集形状: {train_df.shape}")

    # 查看目标变量分布
    # 这很重要，因为：
    # 1. 类别不平衡会影响模型训练
    # 2. 决定是否需要采样策略
    print(f"\n目标变量分布:")
    print(train_df['diagnosed_diabetes'].value_counts(normalize=True))

    # 检查缺失值
    # 缺失值处理策略：
    # 1. 如果很少，可以考虑删除或填充
    # 2. 如果很多，需要特殊的处理策略
    print(f"\n缺失值统计:")
    missing = train_df.isnull().sum()[train_df.isnull().sum() > 0]
    if missing.empty:
        print("没有缺失值")
    else:
        print(missing)

    # 数值特征统计
    # 帮助理解数据范围、异常值等
    print(f"\n数值特征统计:")
    print(train_df.describe())


def main(args):
    """
    主训练函数 - 完整的训练流程

    整个流程：
    1. 数据加载和基础分析
    2. 特征工程（创建新的有意义的特征）
    3. 特征预处理（编码、标准化等）
    4. 模型训练和评估
    5. 预测和生成提交文件

    Args:
        args: 命令行参数
    """
    print("=" * 60)
    print("糖尿病预测模型训练")
    print("=" * 60)

    # 1. 加载数据
    train, test, sample_submission = load_data(args.data_path)

    # 2. 可选的EDA（探索性数据分析）
    if args.eda:
        basic_eda(train)

    # 3. 特征工程
    print("\n=== 特征工程 ===")
    fe = FeatureEngineer()

    # 创建新特征
    # 为什么分步骤创建？
    # 1. 每个特征工程步骤相对独立
    # 2. 便于调试和理解每个步骤的效果
    # 3. 某些特征可能依赖于其他特征
    print("创建交互特征和医学特征...")

    # 对训练集创建特征
    train_features = fe.create_interaction_features(train)
    train_features = fe.create_medical_features(train_features)
    train_features = fe.create_lifestyle_features(train_features)

    # 对测试集创建相同的特征
    # 注意：测试集的转换必须使用与训练集相同的逻辑
    test_features = fe.create_interaction_features(test)
    test_features = fe.create_medical_features(test_features)
    test_features = fe.create_lifestyle_features(test_features)

    # 准备特征列表
    # 排除不需要的列：id（标识符）和diagnosed_diabetes（目标变量）
    exclude_cols = ['id', 'diagnosed_diabetes']
    feature_cols = [col for col in train_features.columns if col not in exclude_cols]
    print(f"特征数量: {len(feature_cols)}")

    # 4. 处理分类特征
    # 分类特征需要转换为数值，因为大多数机器学习算法只能处理数值
    categorical_cols = train_features[feature_cols].select_dtypes(
        include=['object', 'category']
    ).columns.tolist()

    if categorical_cols:
        print(f"发现分类特征: {categorical_cols}")

        # 转换为字符串类型，确保一致性
        for col in categorical_cols:
            train_features[col] = train_features[col].astype(str)
            test_features[col] = test_features[col].astype(str)

        # 使用LabelEncoder编码分类特征
        # 为什么不用OneHotEncoder？
        # 1. LabelEncoder更简单，适合树模型
        # 2. OneHot会产生很多新列，可能使数据变得稀疏
        from sklearn.preprocessing import LabelEncoder
        label_encoders = {}

        for col in categorical_cols:
            le = LabelEncoder()
            # 重要：合并训练集和测试集的唯一值
            # 确保编码器知道所有可能的类别
            # 防止测试集出现训练集没有的类别导致错误
            combined_values = pd.concat([
                train_features[col],
                test_features[col]
            ]).unique()
            le.fit(combined_values)

            # 应用编码
            train_features[col] = le.transform(train_features[col])
            test_features[col] = le.transform(test_features[col])

            # 保存编码器，以便后续使用
            label_encoders[col] = le

    # 5. 准备最终的数据集
    # 分离特征和目标变量
    X_train = train_features[feature_cols]
    y_train = train_features['diagnosed_diabetes']
    X_test = test_features[feature_cols]

    # 6. 初始化模型训练器
    print("\n=== 模型训练 ===")
    trainer = ModelTrainer(random_state=42)

    # 评估基础模型
    if args.evaluate:
        results = trainer.evaluate_models(X_train, y_train, cv=args.cv)
        print("\n模型评估完成")

    # 超参数优化
    if args.optimize:
        print(f"\n=== 超参数优化 ({args.trials} 次试验) ===")
        best_params = trainer.optimize_hyperparameters(
            X_train, y_train,
            model_type=args.model_type,
            n_trials=args.trials
        )
    else:
        best_params = None

    # 训练最终模型
    print("\n=== 训练最终模型 ===")
    final_model = trainer.train_final_model(X_train, y_train, params=best_params)

    # 特征重要性
    feature_importance = trainer.get_feature_importance(top_n=20)
    if feature_importance is not None:
        print("\n前20个重要特征:")
        print(feature_importance)

    # 保存模型
    if args.save_model:
        model_path = f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
        trainer.save_model(model_path)

    # 预测测试集
    print("\n=== 生成预测 ===")
    predictions = final_model.predict_proba(X_test)[:, 1]

    # 创建提交文件
    submission = pd.DataFrame({
        'id': test['id'],
        'diagnosed_diabetes': predictions
    })

    # 根据阈值转换为二分类
    threshold = args.threshold
    submission['diagnosed_diabetes'] = (submission['diagnosed_diabetes'] > threshold).astype(int)

    # 保存提交文件
    submission_file = args.output
    submission.to_csv(submission_file, index=False)
    print(f"提交文件已保存: {submission_file}")

    # 显示预测分布
    print("\n预测分布:")
    print(submission['diagnosed_diabetes'].value_counts(normalize=True))

    # 如果有验证集，计算验证分数
    if args.validate:
        from sklearn.model_selection import train_test_split
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
        )
        val_model = type(final_model)(**final_model.get_params())
        val_model.fit(X_tr, y_tr)
        val_pred = val_model.predict_proba(X_val)[:, 1]
        val_auc = trainer.calculate_metrics(y_val, (val_pred > 0.5).astype(int), val_pred)['roc_auc']
        print(f"\n验证集 AUC: {val_auc:.4f}")

    print("\n训练完成!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="糖尿病预测模型训练")

    # 数据参数
    parser.add_argument('--data_path', type=str, default='data',
                       help='数据文件路径')
    parser.add_argument('--output', type=str, default='submission.csv',
                       help='输出文件名')

    # 训练参数
    parser.add_argument('--cv', type=int, default=5,
                       help='交叉验证折数')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='分类阈值')
    parser.add_argument('--model_type', type=str, default='lightgbm',
                       choices=['lightgbm', 'xgboost', 'catboost'],
                       help='要优化的模型类型')

    # 功能开关
    parser.add_argument('--eda', action='store_true',
                       help='显示基础EDA信息')
    parser.add_argument('--evaluate', action='store_true',
                       help='评估多个基础模型')
    parser.add_argument('--optimize', action='store_true',
                       help='进行超参数优化')
    parser.add_argument('--validate', action='store_true',
                       help='使用验证集评估')
    parser.add_argument('--save_model', action='store_true',
                       help='保存训练好的模型')

    # 优化参数
    parser.add_argument('--trials', type=int, default=50,
                       help='Optuna优化试验次数')

    args = parser.parse_args()

    main(args)